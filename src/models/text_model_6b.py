"""Stage 6B text model: learn the entities, the graph and the query roles from text.

No mention -> entity mapping is given (6A gave it by name identity). Pipeline:

    tokens ──► token encoder (as 6A: hashed char-trigrams + capitalisation + in-sentence
               position, 2 transformer layers run per sentence) ──► h_t
    mention score    mu_t = σ(MLP(h_t))                               (learned detection)
    identity vector  z_t  = normalize(W_z · trigram_embedding(t))     (context-free, so
                     every occurrence of the same lower-cased string has the same z;
                     W_z starts as the identity, plurals / typos / names are separated
                     or merged by what training makes of the trigram table and W_z)
    entity slots     seeded slot attention over the identity vectors:
                       1. seeds (no gradient): greedy over all tokens, highest mu first,
                          up to ``max_slots``; a token starts a new slot unless
                          cos(z, z_seed) > θ for an existing seed (the coreference bias).
                          Low-mu slots carry little mass in A, so they add little.
                       2. ``sa_iters`` rounds of soft assignment + prototype update
                          A[t, k] = mu_t · softmax_k([z_t·c_k, θ] / τ)   (last column =
                          "no entity"), c_k = normalize(Σ_t A[t, k] z_t)
                       3. entries of A below ``a_floor`` are set to 0, so slot pairs whose
                          tokens never share a sentence get E exactly 0 (as in 6A)
    relations        R[t, t'] = σ(MLP[h_t, h_t', h_t*h_t'])  for every ordered pair of
                     distinct tokens in a fact sentence ("t is a t'")
    soft adjacency   E[y, x] = 1 - exp(Σ_{t,t'} A[t, x] A[t', y] log(1 - R[t, t']))
                     (noisy-or lifted through A; receiver y hears from sender x; diagonal 0)
    query roles      per question token, 3 logits (root, option 0, option 1) + log mu,
                     softmax over the question's tokens, lifted to slots through A
    slots V_0[k] = Σ_t A[t, k] W h_t / Σ_t A[t, k] + Σ_role pointer_role[k] · role_emb
    V_0, E ──► processor (LIMINAL ``LatentWorkspace`` or soft GIN-max, as 6A) ──► readout
               [root, opt0, opt1, root-opt0, root-opt1] read through the soft pointers.

Deviation from proposal §3, recorded in the SUMMARY: the slots are *seeded* from the
mentions instead of starting from random slot vectors (random-init slot attention binds
unreliably, and a merged pair of entities breaks reachability). The seeding step is the
only non-differentiable part; slot count is data-dependent and grows at inference.

``edge_source`` (evaluation switch): ``learned``, ``none``, ``gold`` (gold edges placed
on the slots that hold each entity's mentions) or ``corrected`` (learned E with those
slot pairs raised to >= 0.99 and every other pair lowered to <= 0.01).
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_text_batch import BUCKETS, MAX_TOK_LEN
from src.models.baselines import BaselineProcessor
from src.models.decoder import Decoder
from src.models.latent_workspace import LatentWorkspace
from src.models.text_model import GIN_WIDTH, PROCESSORS


class EntityTextReasoner(nn.Module):
    entities = "learned"

    def __init__(self, cfg, processor: str = "liminal", d_tok: int = 64, enc_layers: int = 2,
                 heads: int = 4, ff: int = 128, theta: float = 0.6, tau: float = 0.1, sa_iters: int = 2,
                 a_floor: float = 0.01, max_slots: int = 96, mention_bias: float = 2.0,
                 mentions: str = "none", roles: str = "learned", edge_mode: str = "soft"):
        super().__init__()
        if processor not in PROCESSORS:
            raise ValueError(f"processor must be one of {PROCESSORS}, got {processor!r}")
        self.processor_kind = processor
        self.theta, self.tau, self.sa_iters, self.a_floor = theta, tau, sa_iters, a_floor
        self.max_slots = max_slots
        if mentions not in ("none", "learned"):
            raise ValueError(mentions)
        # "none" (default since smoke 2): no mention score; every identity cluster is a slot
        # and A is the plain soft assignment. "learned": mu_t gates A (smokes 1-2, collapsed).
        self.mentions = mentions
        if roles not in ("learned", "given"):
            raise ValueError(roles)
        # "given": the root / option pointers are one-hot on the slot holding most of that
        # gold entity's mention mass (query roles from labels, as in 6A). An intermediate
        # rung: entities and edges are still learned. "learned": pointers from the question.
        self.roles = roles
        # Stage 6C: "st" = straight-through hard edges (forward: E > 0.5 as 0/1, backward: the soft E), so the
        # processor never sees weak leaked edges. "soft" (6B): the noisy-or E as is.
        if edge_mode not in ("soft", "st"):
            raise ValueError(edge_mode)
        self.edge_mode = edge_mode
        d = cfg.latent_dim
        self.emb = nn.EmbeddingBag(BUCKETS, d_tok, mode="mean")
        self.cap = nn.Embedding(2, d_tok)
        self.pos = nn.Embedding(MAX_TOK_LEN, d_tok)
        layer = nn.TransformerEncoderLayer(d_tok, heads, ff, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        if mentions == "learned":
            self.mention = nn.Sequential(nn.Linear(d_tok, d_tok), nn.ReLU(), nn.Linear(d_tok, 1))
            nn.init.constant_(self.mention[-1].bias, mention_bias)  # start with every token a candidate
        self.ident = nn.Linear(d_tok, d_tok, bias=False)
        with torch.no_grad():
            self.ident.weight.copy_(torch.eye(d_tok))
        self.rel = nn.Sequential(nn.Linear(3 * d_tok, d_tok), nn.ReLU(), nn.Linear(d_tok, 1))
        self.qrole = nn.Linear(d_tok, 3)
        self.slot_in = nn.Linear(d_tok, d)
        self.role = nn.Embedding(4, d)          # 0 none, 1 root, 2 option 0, 3 option 1
        if processor == "liminal":
            self.cfg = cfg
            self.workspace = LatentWorkspace(cfg)
            from src.models.message_passing import MessagePassingLayer
            for mod in self.workspace.modules():         # exact, faster: messages on neighbour pairs only
                if isinstance(mod, MessagePassingLayer):
                    mod.sparse_messages = True
        else:
            self.cfg = dataclasses.replace(cfg, processor="gin", processor_tied=True,
                                           processor_width=GIN_WIDTH, aggregation="max")
            self.workspace = BaselineProcessor(self.cfg, soft_edges=True)
        self.decoder = Decoder(latent_dim=d, hidden_dim=cfg.decoder_hidden_dim, num_classes=2,
                               input_dim=5 * d)
        self.reach_head = nn.Linear(d, 1)
        self.edge_source = "learned"

    # ---- steps / bookkeeping -----------------------------------------------------------
    @property
    def reasoning_steps(self) -> int:
        return int(self.workspace.config.reasoning_steps)

    def set_steps(self, steps: int) -> None:
        object.__setattr__(self.workspace.config, "reasoning_steps", int(steps))

    def param_groups(self) -> dict[str, int]:
        def n(mods):
            return sum(p.numel() for m in mods for p in m.parameters())
        return {"embeddings": n([self.emb]), "encoder": n([self.cap, self.pos, self.enc]),
                "entities": n([getattr(self, "mention", nn.Identity()), self.ident]), "relation_scorer": n([self.rel]),
                "roles": n([self.qrole]), "slots": n([self.slot_in, self.role]),
                "processor": n([self.workspace]), "readout": n([self.decoder, self.reach_head]),
                "total": sum(p.numel() for p in self.parameters())}

    # ---- entity slots ------------------------------------------------------------------
    @torch.no_grad()
    def _seeds(self, b: dict[str, Any], mu: Tensor, z: Tensor) -> list[list[int]]:
        """Greedy seeding per example (flat token indices of the seeds)."""
        mu_n, z_n = mu.numpy(), z.numpy()
        ex_n, ty_n = b["tok_ex"].numpy(), b["tok_type"].numpy()
        out = []
        for e in range(len(b["ids"])):
            # rank-based: every token is a candidate, highest mu first, up to max_slots
            # (an absolute mu > 0.5 cut let the sparsity term empty every slot: smoke 1)
            idx = np.nonzero(ex_n == e)[0]
            if len(idx) == 0:
                out.append([])
                continue
            # one representative per lower-cased string (identical z), with that string's max mu
            order = idx[np.lexsort((idx, -mu_n[idx]))]
            _, first = np.unique(ty_n[order], return_index=True)
            reps = order[np.sort(first)]
            Z = z_n[reps]
            covered = np.zeros(len(reps), dtype=bool)
            seeds = []
            for i in range(len(reps)):
                if covered[i]:
                    continue
                seeds.append(int(reps[i]))
                covered |= (Z @ Z[i]) > self.theta
                if len(seeds) >= self.max_slots:
                    break
            out.append(seeds)
        return out

    def _assign(self, b: dict[str, Any], mu: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """Soft mention -> slot matrix A [B, Tmax, K] and slot mask [B, K]."""
        B, Tm = len(b["ids"]), b["Tmax"]
        seeds = self._seeds(b, mu.detach(), z.detach())
        K = max(1, max(len(s) for s in seeds))
        pidx = b["tok_ex"] * Tm + b["tok_rank"]
        Zp = z.new_zeros(B * Tm, z.shape[-1]).index_copy(0, pidx, z).view(B, Tm, -1)
        Mp = mu.new_zeros(B * Tm).index_copy(0, pidx, mu).view(B, Tm)
        C = z.new_zeros(B, K, z.shape[-1])
        smask = torch.zeros(B, K, dtype=torch.bool)
        for e, s in enumerate(seeds):
            if s:
                C[e, :len(s)] = z[torch.tensor(s)]
                smask[e, :len(s)] = True
        null = torch.full((B, Tm, 1), self.theta / self.tau, dtype=z.dtype)
        for it in range(self.sa_iters + 1):
            logits = torch.einsum("btd,bkd->btk", Zp, C) / self.tau
            logits = logits.masked_fill(~smask.unsqueeze(1), float("-inf"))
            A = torch.softmax(torch.cat([logits, null], -1), -1)[..., :K] * Mp.unsqueeze(-1)
            if it < self.sa_iters:
                C = F.normalize(torch.einsum("btk,btd->bkd", A, Zp), dim=-1)
                C = torch.where(smask.unsqueeze(-1), C, torch.zeros_like(C))
        A = A * (A > self.a_floor).to(A.dtype)
        return A, smask

    # ---- forward -----------------------------------------------------------------------
    def forward(self, b: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        x_free = self.emb(b["tri"], b["tri_off"])
        x = x_free + self.cap(b["cap"]) + self.pos(b["tok_pos"])
        S, L = b["S"], b["L"]
        X = x.new_zeros(S, L, x.shape[-1])
        X[b["tok_sent"], b["tok_pos"]] = x
        pad = torch.ones(S, L, dtype=torch.bool)
        pad[b["tok_sent"], b["tok_pos"]] = False
        H = self.enc(X, src_key_padding_mask=pad)
        h = H[b["tok_sent"], b["tok_pos"]]                                       # [Tt, d_tok]
        if self.mentions == "learned":
            mu = torch.sigmoid(self.mention(h).squeeze(-1))                      # [Tt]
        else:
            mu = h.new_ones(h.shape[0])
        z = F.normalize(self.ident(x_free), dim=-1)                              # [Tt, d_tok]
        A, smask = self._assign(b, mu, z)                                        # [B, Tm, K]
        B, Tm, K = A.shape
        pidx = b["tok_ex"] * Tm + b["tok_rank"]
        Af = A.reshape(B * Tm, K)

        # relations over token pairs, lifted to slots (noisy-or through A)
        ha, hb = h[b["tp_a"]], h[b["tp_b"]]
        pair_logit = self.rel(torch.cat([ha, hb, ha * hb], -1)).squeeze(-1)    # [P]
        rel_logit = pair_logit
        if b.get("rewire_seed") is not None:                                     # ablation
            g = torch.Generator().manual_seed(int(b["rewire_seed"]))
            rel_logit = pair_logit[torch.randperm(len(pair_logit), generator=g)]
        log_keep = F.logsigmoid(-rel_logit)                                      # log(1 - R)
        pa, pb = pidx[b["tp_a"]], pidx[b["tp_b"]]
        Q = Af.new_zeros(B * Tm, K).index_add(0, pb, Af[pa] * log_keep.unsqueeze(-1)).view(B, Tm, K)
        Lg = torch.einsum("bty,btx->byx", A, Q)                                  # receiver y, sender x
        eye = torch.eye(K, dtype=torch.bool).unsqueeze(0)
        E_learned = (1.0 - torch.exp(Lg)).masked_fill(eye, 0.0)
        smf = smask.to(A.dtype)
        E_learned = E_learned * smf.unsqueeze(1) * smf.unsqueeze(2)

        # gold entity -> slot map (labels; metrics and the gold/corrected ablations only)
        slot_of = self._slot_of_entity(b, A)                                     # [B, N] (-1 = none)
        if self.edge_source == "learned":
            E = E_learned
            if self.edge_mode == "st":
                E = (E_learned > 0.5).to(A.dtype) + E_learned - E_learned.detach()
        elif self.edge_source == "none":
            E = torch.zeros_like(E_learned)
        elif self.edge_source == "hard":      # Stage 6C: the learned E thresholded at 0.5 (no weak leaked edges)
            E = (E_learned > 0.5).to(A.dtype)
        elif self.edge_source in ("gold", "corrected"):
            G = self._gold_slot_adj(b, slot_of, K) > 0.5
            if self.edge_source == "gold":
                E = G.to(A.dtype)
            else:
                E = torch.where(G, E_learned.clamp(min=0.99), E_learned.clamp(max=0.01))
        else:
            raise ValueError(self.edge_source)

        # slots
        hs = self.slot_in(h)
        Hs = hs.new_zeros(B * Tm, hs.shape[-1]).index_copy(0, pidx, hs).view(B, Tm, -1)
        tot = torch.einsum("btk,btd->bkd", A, Hs)
        cnt = A.sum(1)                                                           # [B, K]
        V0 = tot / cnt.clamp(min=1e-6).unsqueeze(-1)

        # query roles: softmax over the question's tokens, lifted to slots
        qlog = self.qrole(h) + torch.log(mu.clamp(min=1e-6)).unsqueeze(-1)     # [Tt, 3]
        qmask = mu.new_zeros(B * Tm, dtype=torch.bool).index_copy(0, pidx, b["tok_isq"]).view(B, Tm)
        QL = h.new_full((B * Tm, 3), float("-inf")).index_copy(0, pidx, qlog).view(B, Tm, 3)
        QL = QL.masked_fill(~qmask.unsqueeze(-1), float("-inf"))
        p_role = torch.softmax(QL, 1).nan_to_num(0.0)                            # [B, Tm, 3]
        Ahat = A / A.sum(-1, keepdim=True).clamp(min=1e-6)
        ptr = torch.einsum("btr,btk->brk", p_role, Ahat)
        ptr = ptr / ptr.sum(-1, keepdim=True).clamp(min=1e-6)                    # [B, 3, K]
        # the three roles are distinct entities (the question asks "is P an A or a B?"):
        # soft exclusion, option 0 away from the root's slot, option 1 away from both.
        # Without it all three pointers collapsed onto the root (smokes 2-3).
        p_r = ptr[:, 0]
        p_0 = ptr[:, 1] * (1 - p_r)
        p_0 = p_0 / p_0.sum(-1, keepdim=True).clamp(min=1e-6)
        p_1 = ptr[:, 2] * (1 - p_r) * (1 - p_0)
        p_1 = p_1 / p_1.sum(-1, keepdim=True).clamp(min=1e-6)
        ptr = torch.stack([p_r, p_0, p_1], 1)
        if self.roles == "given":
            rows_b = torch.arange(B)
            ptr = torch.zeros(B, 3, K, dtype=A.dtype)
            for r, key in enumerate(("root", "opt0", "opt1")):
                sl = slot_of[rows_b, b[key]]
                ok = sl >= 0
                ptr[rows_b[ok], r, sl[ok]] = 1.0
        if b.get("swap_options"):                                                # ablation
            # swap the two pointers that hold the options (``option_ptrs``; the eval sets it
            # from the best role relabelling, since learned role names are arbitrary)
            i, j = getattr(self, "option_ptrs", (1, 2))
            order = [0, 1, 2]
            order[i], order[j] = j, i
            ptr = ptr[:, order]
        role_w = torch.cat([(smf - ptr.sum(1)).clamp(min=0).unsqueeze(1), ptr], 1)   # [B, 4, K]
        V0 = V0 + torch.einsum("brk,rd->bkd", role_w, self.role.weight)
        V0 = V0 * smf.unsqueeze(-1)

        _, info = self.workspace(V0, E_0=E.unsqueeze(-1), A_0=smf)
        V = info["V_final"]
        hr, h0, h1 = (torch.einsum("bk,bkd->bd", ptr[:, r], V) for r in range(3))
        logits = self.decoder(torch.cat([hr, h0, h1, hr - h0, hr - h1], -1))
        info.update({"pair_logit": pair_logit, "pair_lab": b["tp_lab"], "E": E, "E_learned": E_learned,
                     "active": smf, "V_0": V0, "A": A, "Ahat": Ahat, "mu_all": mu, "ptr": ptr,
                     "slot_of": slot_of, "E_entity": self._entity_view(E_learned, slot_of)})
        if self.mentions == "learned":
            info["mu"] = mu
        return logits, info

    # ---- label-side helpers --------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def _slot_of_entity(b: dict[str, Any], A: Tensor) -> Tensor:
        """Slot holding the most A-mass of each gold entity's mentions (-1 if none)."""
        B, Tm, K = A.shape
        N = b["N"]
        pidx = b["tok_ex"] * Tm + b["tok_rank"]
        rows = A.reshape(B * Tm, K)[pidx[b["g_tok"]]]                             # [G, K]
        mass = A.new_zeros(B * N, K).index_add(0, b["g_ex"] * N + b["g_ent"], rows).view(B, N, K)
        best = mass.argmax(-1)
        return torch.where(mass.amax(-1) > 0, best, torch.full_like(best, -1))

    @staticmethod
    def _gold_slot_adj(b: dict[str, Any], slot_of: Tensor, K: int) -> Tensor:
        B, N = slot_of.shape
        G = torch.zeros(B, K, K)
        bi, ys, xs = torch.nonzero(b["gold_adj"] > 0.5, as_tuple=True)
        sy, sx = slot_of[bi, ys], slot_of[bi, xs]
        ok = (sy >= 0) & (sx >= 0) & (sy != sx)
        G[bi[ok], sy[ok], sx[ok]] = 1.0
        return G

    @staticmethod
    def _entity_view(E: Tensor, slot_of: Tensor) -> Tensor:
        """E read at the gold entities' slots -> [B, N, N]; 0 for missing or merged entities."""
        B, N = slot_of.shape
        s = slot_of.clamp(min=0)
        Ee = E[torch.arange(B)[:, None, None], s[:, :, None], s[:, None, :]]
        ok = (slot_of >= 0)[:, :, None] & (slot_of >= 0)[:, None, :] & (s[:, :, None] != s[:, None, :])
        return Ee * ok.to(E.dtype)

    @torch.no_grad()
    def entity_stats(self, info: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
        """Counts for mention detection, coreference binding and query-role pointers."""
        mu, A, slot_of, ptr = info["mu_all"], info["A"], info["slot_of"], info["ptr"]
        B, Tm, K = A.shape
        gold_m = torch.zeros_like(mu, dtype=torch.bool)
        gold_m[b["g_tok"]] = True
        pred_m = mu > 0.5
        out = {"m_tp": int((pred_m & gold_m).sum()), "m_fp": int((pred_m & ~gold_m).sum()),
               "m_fn": int((~pred_m & gold_m).sum())}
        pidx = b["tok_ex"] * Tm + b["tok_rank"]
        rows = A.reshape(B * Tm, K)[pidx[b["g_tok"]]]
        tslot = torch.where(rows.sum(-1) > 0, rows.argmax(-1), torch.full_like(rows[:, 0], -1, dtype=torch.long))
        g_ex, g_ent = b["g_ex"].numpy(), b["g_ent"].numpy()
        ts = tslot.numpy()
        exact = c_tp = c_fp = c_fn = 0
        for e in range(B):
            m = g_ex == e
            ent, sl = g_ent[m], ts[m]
            same_e = ent[:, None] == ent[None, :]
            same_s = (sl[:, None] == sl[None, :]) & (sl[:, None] >= 0)
            iu = np.triu_indices(len(ent), 1)
            se, ss = same_e[iu], same_s[iu]
            c_tp += int((se & ss).sum())
            c_fp += int((~se & ss).sum())
            c_fn += int((se & ~ss).sum())
            n_ent = int(b["n_ent"][e])
            ok = (sl >= 0).all() and not (se != ss).any() and len(set(ent.tolist())) == n_ent
            exact += int(ok)
        out.update({"c_tp": c_tp, "c_fp": c_fp, "c_fn": c_fn, "bind_exact": exact})
        rows_b = torch.arange(B)
        for r, key in enumerate(("root", "opt0", "opt1")):
            tgt = slot_of[rows_b, b[key]]
            out[f"ptr_{key}"] = int(((ptr[:, r].argmax(-1) == tgt) & (tgt >= 0)).sum())
        a0, a1 = ptr[:, 1].argmax(-1), ptr[:, 2].argmax(-1)
        t0, t1 = slot_of[rows_b, b["opt0"]], slot_of[rows_b, b["opt1"]]
        out["ptr_opts_set"] = int((((a0 == t0) & (a1 == t1)) | ((a0 == t1) & (a1 == t0))).sum())
        # role names are arbitrary to the model: count, for each of the 6 relabellings of
        # (root, opt0, opt1), the examples where all three pointers hit; eval reports the best
        import itertools
        tg = torch.stack([slot_of[rows_b, b["root"]], t0, t1], 1)                     # [B, 3]
        am = ptr.argmax(-1)                                                          # [B, 3]
        for i, perm in enumerate(itertools.permutations(range(3))):
            out[f"ptr_perm{i}"] = int(((am[:, list(perm)] == tg) & (tg >= 0)).all(1).sum())
        out["n_slots"] = int(info["active"].sum())
        return out

    # ---- auxiliary losses ----------------------------------------------------------------
    def reach_loss(self, info: dict[str, Any], b: dict[str, Any]) -> Tensor:
        """S1: per-step reach probe on every gold *mention* token, read through A.

        The probe state of mention token t at step s is Σ_k Ahat[t, k] V_s[k]; its label is
        whether t's gold entity is reachable from the root within s steps (gold graph).
        """
        from src.models.text_model import TextReasoner
        V_steps = info["V_steps"]
        tgt = TextReasoner.reach_targets(b["gold_adj"], b["root"], len(V_steps))   # [T, B, N]
        Ahat = info["Ahat"]
        B, Tm, K = Ahat.shape
        pidx = b["tok_ex"] * Tm + b["tok_rank"]
        rows = Ahat.reshape(B * Tm, K)[pidx[b["g_tok"]]]                          # [G, K]
        ex = b["g_ex"]
        # the head is linear, so w·(Σ_k Ahat_k V_k) + c = Σ_k Ahat_k (w·V_k) + c
        w, c = self.reach_head.weight.squeeze(0), self.reach_head.bias
        logits = torch.stack([(rows * (V @ w)[ex]).sum(-1) for V in V_steps]) + c     # [T, G]
        y = tgt[:, ex, b["g_ent"]]
        return F.binary_cross_entropy_with_logits(logits, y)

    @staticmethod
    def edge_loss(info: dict[str, Any], b: dict[str, Any]) -> Tensor:
        """S2: BCE on token pairs (positive: the mention pair of an 'is a' sentence)."""
        lab = (b["tp_lab"] > 0.5).to(info["pair_logit"].dtype)
        return F.binary_cross_entropy_with_logits(info["pair_logit"], lab)

    @staticmethod
    def mention_l1(info: dict[str, Any]) -> Tensor:
        """Label-free sparsity on the mention scores (mean mu)."""
        return info["mu"].mean()
