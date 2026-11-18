"""Stage 7C fetch model: the 7B system with a learned fetch scorer and a learned stop head.

Loop (per row, up to K turns): process the current page exactly as in 7B (read records, run the
latent graph for a learned number of steps, decode, write the selected exit records), then
  * stop?   stop head on [pooled state, options-visible flag]; forced stop when the fetch budget is
            spent or no candidate is left;
  * fetch   candidates = unfetched pages with a source key that has a record in the store; the
            scorer sees [payload of that record, page contains the options (index lookup)].
            ``order``: learned | random | oracle (a chain page when one is a candidate).
The answer is the decoder's output on the turn the options' page was processed; a row that stops
before that has no answer (scored 0.5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_paged_batch import KEY_DIM
from src.models.budgeted_model import Ctl, BudgetedReasoner
from src.models.keyed_store import KeyedStore


@dataclass
class FetchCtl:
    order: str = "learned"          # learned | random | oracle
    stop: str = "learned"           # learned | gold
    budget: Tensor | None = None    # [B] max pages processed
    tf_prob: float = 0.0            # training: prob. the next page is a chain page when one is a candidate
    gen: torch.Generator | None = None
    rng: Any = None


class FetchReasoner(BudgetedReasoner):
    def __init__(self, cfg, processor: str = "liminal", record_dim: int = 16, cap: int = 4):
        super().__init__(cfg, processor, record_dim=record_dim, use_store=True, cap=cap, persist=False)
        d = cfg.latent_dim
        self.stop_head = nn.Sequential(nn.Linear(d + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        self.fetch_head = nn.Sequential(nn.Linear(record_dim + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def param_groups(self) -> dict[str, int]:
        g = super().param_groups()
        g["fetch_control"] = sum(p.numel() for m in (self.stop_head, self.fetch_head) for p in m.parameters())
        g["total"] = sum(p.numel() for p in self.parameters())
        return g

    @staticmethod
    def _gather(batch: dict[str, Any], cur: Tensor) -> dict[str, Any]:
        rows = torch.arange(batch["B"])
        pg = {k: batch[k][rows, cur] for k in ("adj", "active", "key", "role", "r0", "need", "exit", "t_star")}
        pg["root_slot"] = batch["root_slot"] if bool((cur == 0).all()) else torch.where(
            cur == 0, batch["root_slot"], torch.full_like(batch["root_slot"], -1))
        pg["opt0"], pg["opt1"] = batch["opt0"], batch["opt1"]
        return pg

    def forward(self, batch: dict[str, Any], ctl: Ctl | None = None, fc: FetchCtl | None = None):
        ctl, fc = ctl or Ctl(), fc or FetchCtl()
        B, K = batch["B"], batch["K"]
        rows = torch.arange(B)
        store = KeyedStore.empty(B, KEY_DIM, self.record_dim)
        cur = torch.zeros(B, dtype=torch.long)
        fetched = torch.zeros(B, K, dtype=torch.bool)
        live = torch.ones(B, dtype=torch.bool)
        ans = torch.zeros(B, 2)
        ans_valid = torch.zeros(B, dtype=torch.bool)
        n_fetch, used = torch.zeros(B), torch.zeros(B)
        qp = batch["qpage"]
        log = {k: [] for k in ("V_steps", "halt_logits", "gate_logits", "pg", "live", "stop_logit", "fetch_logit",
                               "fetch_target", "avail", "is_q", "steps", "sel", "sel_gold")}
        for f in range(K):
            pg = self._gather(batch, cur)
            fetched[rows, cur] |= live
            active = pg["active"]
            V0 = self.role(pg["role"]) * active.unsqueeze(-1)
            pay, hit = store.read(pg["key"], active)
            V0 = V0 + self.read_inj(pay) * hit.unsqueeze(-1)
            if ctl.halt == "gold":
                s = pg["t_star"].clone()
                if ctl.jitter and ctl.rng is not None:
                    s = s + torch.tensor([ctl.rng.randint(0, ctl.jitter) for _ in range(B)])
                T = int(s.max())
            elif ctl.halt == "fixed":
                s = torch.full((B,), int(ctl.fixed_steps))
                T = int(s.max())
            else:
                T = ctl.t_max
            self.set_steps(T)
            _, info = self.workspace(V0, E_0=pg["adj"].unsqueeze(-1), A_0=active)
            Vs = info["V_steps"]
            stack = torch.stack(Vs)
            hl = self._halt_logits(stack, active)
            if ctl.halt == "learned":
                s = ((hl > 0).cumsum(0) == 0).sum(0) + 1
            s = s.clamp(min=1, max=T).long()
            V = stack[s - 1, rows]
            used = used + s * live
            n_fetch = n_fetch + live.float()
            has_root = (pg["root_slot"] >= 0).to(V.dtype).unsqueeze(-1)
            hr = V[rows, pg["root_slot"].clamp(min=0)] * has_root
            h0, h1 = V[rows, pg["opt0"]], V[rows, pg["opt1"]]
            logits = self.decoder(torch.cat([hr, h0, h1, hr - h0, hr - h1], -1))
            is_q = (cur == qp) & live
            ans = torch.where(is_q.unsqueeze(1), logits, ans)
            ans_valid = ans_valid | is_q
            g = self.gate_head(V).squeeze(-1)
            sel = self._select(g, pg, ctl, self.cap)
            pay_w = self.write_proj(V) * torch.sigmoid(g).unsqueeze(-1)
            store = store.write(pg["key"], pay_w * live.view(B, 1, 1), sel & live.unsqueeze(1), f, cap=self.cap, score=g)
            # stop decision
            pooled = (V * active.unsqueeze(-1) - 1e4 * (1 - active.unsqueeze(-1))).amax(1)
            opt_flag = (pg["role"] == 2).any(1).float().unsqueeze(1)
            stop_logit = self.stop_head(torch.cat([pooled, opt_flag], -1)).squeeze(-1)
            stop_now = is_q if fc.stop == "gold" else (stop_logit > 0)
            if fc.budget is not None:
                stop_now = stop_now | (n_fetch >= fc.budget)
            # candidates
            flat_k = batch["src_key"].reshape(B, K * 3, KEY_DIM)
            flat_m = batch["src_mask"].reshape(B, K * 3).float()
            spay, shit = store.read(flat_k, flat_m)
            spay, shit = spay.view(B, K, 3, -1), shit.view(B, K, 3)
            page_pay = (spay * shit.unsqueeze(-1)).sum(2)
            avail = shit.any(2) & ~fetched
            has_opt = F.one_hot(qp, K).float().unsqueeze(-1)
            score = self.fetch_head(torch.cat([page_pay, has_opt], -1)).squeeze(-1)
            tgt = (batch["chain"] & avail).float()
            if fc.order == "random":
                pick_score = torch.rand(B, K, generator=fc.gen)
            elif fc.order == "oracle":
                pick_score = tgt + 0.01 * torch.rand(B, K, generator=fc.gen) if fc.gen else tgt
            else:
                pick_score = score
            if fc.tf_prob > 0 and fc.rng is not None:
                use = torch.tensor([fc.rng.random() < fc.tf_prob for _ in range(B)]).unsqueeze(1)
                pick_score = torch.where(use & (tgt.sum(1, keepdim=True) > 0), tgt + 0.01 * torch.rand(B, K), pick_score)
            nxt = pick_score.masked_fill(~avail, -1e9).argmax(1)
            for k, v in (("V_steps", Vs), ("halt_logits", hl), ("gate_logits", g), ("pg", pg), ("live", live.clone()),
                         ("stop_logit", stop_logit), ("fetch_logit", score), ("fetch_target", tgt), ("avail", avail),
                         ("is_q", is_q), ("steps", s), ("sel", sel), ("sel_gold", pg["need"] > 0)):
                log[k].append(v)
            live = live & ~stop_now & avail.any(1)
            cur = torch.where(live, nxt, cur)
            if not bool(live.any()):
                break
        self.set_steps(24)
        info = dict(log, store=store, n_fetch=n_fetch, steps_used=used, ans=ans, ans_valid=ans_valid)
        return ans, info

    # ---- losses (all weighted by whether the row was still running) ------------------------
    def losses(self, info: dict[str, Any], batch: dict[str, Any], fetch_labels: bool = True) -> dict[str, Tensor]:
        out = {}
        v = info["ans_valid"]
        out["ce"] = F.cross_entropy(info["ans"][v], batch["label"][v]) if v.any() else info["ans"].sum() * 0
        reach = halt = gate = stop = fetch = 0.0
        nr = nh = ng = ns = nf = 0.0
        for i, live in enumerate(info["live"]):
            pg = info["pg"][i]
            lw = live.float()
            tgt = self.reach_targets(pg["adj"], pg["r0"], len(info["V_steps"][i]))
            lg = self.reach_head(torch.stack(info["V_steps"][i])).squeeze(-1)
            w = (pg["active"] * lw.unsqueeze(1)).unsqueeze(0).expand_as(lg)
            reach = reach + (F.binary_cross_entropy_with_logits(lg, tgt, reduction="none") * w).sum()
            nr += float(w.sum())
            hl = info["halt_logits"][i]
            T = hl.shape[0]
            ht = (torch.arange(1, T + 1).unsqueeze(1) >= pg["t_star"].unsqueeze(0)).float()
            halt = halt + (F.binary_cross_entropy_with_logits(hl, ht, reduction="none") * lw.unsqueeze(0)).sum()
            nh += T * float(lw.sum())
            gg = info["gate_logits"][i]
            gate = gate + (F.binary_cross_entropy_with_logits(gg, pg["need"], pos_weight=torch.tensor(3.0), reduction="none")
                           * pg["active"] * lw.unsqueeze(1)).sum()
            ng += float((pg["active"] * lw.unsqueeze(1)).sum())
            stop = stop + (F.binary_cross_entropy_with_logits(info["stop_logit"][i], info["is_q"][i].float(),
                                                              reduction="none") * lw).sum()
            ns += float(lw.sum())
            tg, av = info["fetch_target"][i], info["avail"][i]
            rows = live & (tg.sum(1) > 0)
            if rows.any():
                lp = torch.log_softmax(info["fetch_logit"][i].masked_fill(~av, -1e9), 1)
                fetch = fetch - ((tg / tg.sum(1, keepdim=True).clamp(min=1)) * lp)[rows].sum()
                nf += float(rows.sum())
        out.update(reach=reach / max(nr, 1), halt=halt / max(nh, 1), gate=gate / max(ng, 1), stop=stop / max(ns, 1),
                   fetch=fetch / max(nf, 1) if nf else torch.zeros(()))
        return out
