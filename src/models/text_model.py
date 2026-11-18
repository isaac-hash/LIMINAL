"""Stage 6A text model: learn the graph from text, then reason over it.

    sentences ──► token encoder (hashed char-trigrams + 2 transformer layers, run
                  per sentence, so sentence order carries no information)
              ──► mention states h_m (mentions located by name identity, 6A)
              ──► relation scorer over the two mentions of every fact sentence:
                  p(x is a y) = σ(MLP[h_x, h_y, h_x*h_y])          (directed)
              ──► soft adjacency E[b, y, x] = 1 - Π (1 - p)          (noisy-or over
                  sentences; receiver y hears from sender x, i.e. messages flow
                  root -> descendants, as in the facts track's ``reversed`` setting)
    slots V_0[k] = mean_m W h_m over entity k's mentions + role (root / option)
    V_0, E ──► processor (LIMINAL ``LatentWorkspace`` or soft GIN-max) ──► readout
               [root, opt0, opt1, root-opt0, root-opt1] ──► decoder (2 options)

E is exactly 0 for pairs that never share a sentence and in (0, 1) for pairs that do,
so both processors see the same neighbour set (all co-mentioned pairs) and the same
soft weights: LIMINAL gates messages by a·E/(1+E) (its own edge gating), and the soft
GIN-max aggregates max_j (E_ij · v_j).

``edge_source`` is an evaluation switch: ``learned`` (default), ``gold`` (the true
adjacency), ``corrected`` (learned E with its errors fixed but its neighbour support,
every co-mentioned pair, kept; this separates parsing errors from reasoning errors
without the support shift that ``gold`` causes) or ``none`` (ablation).
"""
from __future__ import annotations

import dataclasses
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_text_batch import BUCKETS, MAX_TOK_LEN
from src.models.baselines import BaselineProcessor
from src.models.decoder import Decoder
from src.models.latent_workspace import LatentWorkspace

PROCESSORS = ("liminal", "gin_soft")
GIN_WIDTH = 296   # Stage 5 B4/B5: tied GIN-max width matched to LIMINAL's 38,466 processor params


class TextReasoner(nn.Module):
    def __init__(self, cfg, processor: str = "liminal", d_tok: int = 64, enc_layers: int = 2,
                 heads: int = 4, ff: int = 128):
        super().__init__()
        if processor not in PROCESSORS:
            raise ValueError(f"processor must be one of {PROCESSORS}, got {processor!r}")
        self.processor_kind = processor
        d = cfg.latent_dim
        self.emb = nn.EmbeddingBag(BUCKETS, d_tok, mode="mean")
        self.cap = nn.Embedding(2, d_tok)
        self.pos = nn.Embedding(MAX_TOK_LEN, d_tok)
        layer = nn.TransformerEncoderLayer(d_tok, heads, ff, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.rel = nn.Sequential(nn.Linear(3 * d_tok, d_tok), nn.ReLU(), nn.Linear(d_tok, 1))
        self.slot_in = nn.Linear(d_tok, d)
        self.role = nn.Embedding(3, d)          # 0 none, 1 root, 2 option
        if processor == "liminal":
            self.cfg = cfg
            self.workspace = LatentWorkspace(cfg)
        else:
            self.cfg = dataclasses.replace(cfg, processor="gin", processor_tied=True,
                                           processor_width=GIN_WIDTH, aggregation="max")
            self.workspace = BaselineProcessor(self.cfg, soft_edges=True)
        self.decoder = Decoder(latent_dim=d, hidden_dim=cfg.decoder_hidden_dim, num_classes=2,
                               input_dim=5 * d)
        self.reach_head = nn.Linear(d, 1)
        self.edge_source = "learned"

    # ---- steps -------------------------------------------------------------------------
    @property
    def reasoning_steps(self) -> int:
        return int(self.workspace.config.reasoning_steps)

    def set_steps(self, steps: int) -> None:
        object.__setattr__(self.workspace.config, "reasoning_steps", int(steps))

    def param_groups(self) -> dict[str, int]:
        def n(mods):
            return sum(p.numel() for m in mods for p in m.parameters())
        return {"embeddings": n([self.emb]), "encoder": n([self.cap, self.pos, self.enc]),
                "relation_scorer": n([self.rel]), "slots": n([self.slot_in, self.role]),
                "processor": n([self.workspace]), "readout": n([self.decoder, self.reach_head]),
                "total": sum(p.numel() for p in self.parameters())}

    # ---- forward -----------------------------------------------------------------------
    def encode(self, b: dict[str, Any]) -> Tensor:
        x = self.emb(b["tri"], b["tri_off"]) + self.cap(b["cap"]) + self.pos(b["tok_pos"])
        S, L = b["S"], b["L"]
        X = x.new_zeros(S, L, x.shape[-1])
        X[b["tok_sent"], b["tok_pos"]] = x
        pad = torch.ones(S, L, dtype=torch.bool)
        pad[b["tok_sent"], b["tok_pos"]] = False
        H = self.enc(X, src_key_padding_mask=pad)
        return H[b["m_sent"], b["m_tok"]]                       # [M, d_tok]

    def forward(self, b: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        h = self.encode(b)
        B, N = len(b["ids"]), b["N"]
        ha, hb = h[b["p_ma"]], h[b["p_mb"]]
        pair_logit = self.rel(torch.cat([ha, hb, ha * hb], -1)).squeeze(-1)    # [P]

        # soft adjacency, noisy-or over the sentences that mention a pair
        flat = b["p_ex"] * N * N + b["p_y"] * N + b["p_x"]                     # receiver y, sender x
        log_keep = F.logsigmoid(-pair_logit)                                    # log(1 - p)
        acc = h.new_zeros(B * N * N).index_add(0, flat, log_keep)
        E_learned = (1.0 - torch.exp(acc)).view(B, N, N)
        if self.edge_source == "learned":
            E = E_learned
        elif self.edge_source == "gold":
            E = b["gold_adj"].to(h.dtype)
        elif self.edge_source == "corrected":
            # learned E with its errors fixed but its support kept: gold edges raised to
            # >= 0.99, other co-mentioned pairs lowered to <= 0.01 (non-candidates stay 0)
            G = b["gold_adj"].to(h.dtype) > 0.5
            E = torch.where(G, E_learned.clamp(min=0.99), E_learned.clamp(max=0.01))
        elif self.edge_source == "none":
            E = torch.zeros_like(E_learned)
        else:
            raise ValueError(self.edge_source)

        # slots: mean of the projected mention states of each entity, plus roles
        slot = b["m_ex"] * N + b["m_ent"]
        d = self.cfg.latent_dim
        tot = h.new_zeros(B * N, d).index_add(0, slot, self.slot_in(h))
        cnt = h.new_zeros(B * N).index_add(0, slot, torch.ones_like(slot, dtype=h.dtype))
        V0 = (tot / cnt.clamp(min=1.0).unsqueeze(-1)).view(B, N, d)
        active = (cnt > 0).view(B, N).to(h.dtype)
        rows = torch.arange(B)
        role = torch.zeros(B, N, dtype=torch.long)
        role[rows, b["opt0"]] = 2
        role[rows, b["opt1"]] = 2
        role[rows, b["root"]] = 1
        V0 = V0 + self.role(role) * active.unsqueeze(-1)

        _, info = self.workspace(V0, E_0=E.unsqueeze(-1), A_0=active)
        V = info["V_final"]
        hr, h0, h1 = V[rows, b["root"]], V[rows, b["opt0"]], V[rows, b["opt1"]]
        logits = self.decoder(torch.cat([hr, h0, h1, hr - h0, hr - h1], -1))
        info.update({"pair_logit": pair_logit, "E": E, "E_learned": E_learned, "active": active, "V_0": V0})
        return logits, info

    # ---- auxiliary losses --------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def reach_targets(adj: Tensor, root: Tensor, steps: int) -> Tensor:
        """r_t[i] = r_{t-1}[i] or any_j(adj[i, j] and r_{t-1}[j]); r_0 = root. -> [T, B, N]."""
        adj = adj > 0.5
        B, N = adj.shape[:2]
        r = torch.zeros(B, N, dtype=torch.bool)
        r[torch.arange(B), root] = True
        out = []
        for _ in range(steps):
            r = r | (adj & r.unsqueeze(1)).any(2)
            out.append(r)
        return torch.stack(out).float()

    def reach_loss(self, info: dict[str, Any], b: dict[str, Any]) -> Tensor:
        """S1: per-step reach probe on every entity slot, labels from the gold graph."""
        V_steps = info["V_steps"]
        tgt = self.reach_targets(b["gold_adj"], b["root"], len(V_steps))
        logits = self.reach_head(torch.stack(V_steps)).squeeze(-1)             # [T, B, N]
        w = info["active"].unsqueeze(0).expand_as(logits)
        bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        return (bce * w).sum() / w.sum().clamp(min=1.0)

    @staticmethod
    def edge_loss(info: dict[str, Any], b: dict[str, Any]) -> Tensor:
        """S2: BCE on every directed candidate pair, labels from the gold graph."""
        return F.binary_cross_entropy_with_logits(info["pair_logit"], b["p_lab"])
