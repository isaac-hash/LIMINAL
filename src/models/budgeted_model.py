"""Stage 7B budgeted paged model: learned write selection under a record budget and
learned halting under a step budget, on top of the 7A system.

Per page (turn), as in 7A except:
  * roles: none / root / option / **exit** (a given cue: "this entity continues on a later
    page"; reached and unreached exits are generated identically, so the cue says nothing
    about reachability);
  * steps: the page runs ``s`` message-passing steps, chosen per row:
        ``halt="learned"``  first step whose halt probability exceeds 0.5 (capped by the remaining
                            episode budget); the halt head sees pooled state and its change
        ``halt="gold"``     the step at which the page's reach set stops growing, plus jitter
                            (training teacher forcing; evaluation ablation)
        ``halt="fixed"``    the same ``fixed_steps`` on every page
  * write selection: gate logit g_i = gate_head(V_i); the page writes the slots with g_i > 0,
    at most ``budget`` of them (top by g). Payload is scaled by sigmoid(g_i);
    ``sel`` = learned | gold (reached exits) | random (as many random slots as the learned
    gate picked) | topm (top ``budget`` by g, no threshold);
  * the store holds at most ``cap`` records (least recently written evicted first).
``persist=True`` (B2): no store; the previous page's whole latent state (keyed) is carried
into the next page instead.

Supervision (set by the trainer): W0 answers only; W1 + reach probe + halt labels (gold
steps-to-fixed-point); W2 + gate labels (reached exits). The labels come from the input graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_paged_batch import KEY_DIM
from src.models.keyed_store import KeyedStore
from src.models.paged_model import Hook, PagedReasoner

T_MAX = 24


@dataclass
class Ctl:
    sel: str = "learned"            # learned | gold | random | topm
    halt: str = "fixed"             # learned | gold | fixed
    fixed_steps: Any = 12           # int, or LongTensor [B]
    budget: Tensor | None = None    # [B] episode step budget (None = unlimited)
    tf_prob: float = 0.0            # training: prob. a row's selection is the gold one
    jitter: int = 0                 # training: gold stop + randint(0, jitter)
    t_max: int = T_MAX
    gen: torch.Generator | None = None
    rng: Any = None                 # python random.Random for jitter / teacher forcing
    persist_floor: int = 1          # at least this many steps per page


class BudgetedReasoner(PagedReasoner):
    def __init__(self, cfg, processor: str = "liminal", record_dim: int = 16, use_store: bool = True,
                 cap: int = 4, persist: bool = False):
        super().__init__(cfg, processor, record_dim=record_dim, use_store=use_store and not persist)
        d = cfg.latent_dim
        self.cap, self.persist = cap, persist
        self.role = nn.Embedding(4, d)
        self.gate_head = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, 1))
        nn.init.constant_(self.gate_head[2].bias, 2.0)           # start by writing (top-budget)
        self.halt_head = nn.Sequential(nn.Linear(2 * d, 32), nn.ReLU(), nn.Linear(32, 1))
        if persist:
            self.carry_inj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def param_groups(self) -> dict[str, int]:
        g = super().param_groups()
        n = lambda mods: sum(p.numel() for m in mods for p in m.parameters())  # noqa: E731
        extra = [self.gate_head, self.halt_head] + ([self.carry_inj] if self.persist else [])
        g["control"] = n(extra)
        g["total"] = sum(p.numel() for p in self.parameters())
        return g

    # ---- pieces ------------------------------------------------------------------------
    def _halt_logits(self, stack: Tensor, active: Tensor) -> Tensor:
        """stack [T, B, N, d] -> [T, B]; feature = max-pool of the state and mean |change| per step."""
        a = active.unsqueeze(0).unsqueeze(-1)
        pool = (stack * a - 1e4 * (1 - a)).amax(2)
        prev = torch.cat([torch.zeros_like(stack[:1]), stack[:-1]], 0)
        delta = ((stack - prev).abs() * a).sum(2) / active.sum(1).clamp(min=1).view(1, -1, 1)
        return self.halt_head(torch.cat([pool, delta], -1)).squeeze(-1)

    # hooks overridden by the Stage 7F selective models (defaults = the 7B behaviour)
    def _run_page(self, V0: Tensor, adj: Tensor, active: Tensor, T: int) -> dict[str, Any]:
        self.set_steps(T)
        return self.workspace(V0, E_0=adj.unsqueeze(-1), A_0=active)[1]

    def _page_halt(self, page: dict[str, Any], stack: Tensor, active: Tensor) -> Tensor:
        return self._halt_logits(stack, active)

    def _page_gate(self, page: dict[str, Any], V: Tensor, s: Tensor, rows: Tensor) -> Tensor:
        return self.gate_head(V).squeeze(-1)

    def _select(self, g: Tensor, pg: dict[str, Any], ctl: Ctl, budget: int) -> Tensor:
        active = pg["active"] > 0
        gm = g.masked_fill(~active, -1e9)
        k = min(budget, g.shape[1])
        top = gm.topk(k, dim=1)
        learned = torch.zeros_like(active)
        learned.scatter_(1, top.indices, top.values > (-1e8 if ctl.sel == "topm" else 0.0))
        learned &= active
        if ctl.sel in ("learned", "topm"):
            sel = learned
        elif ctl.sel == "gold":
            sel = pg["need"] > 0
        elif ctl.sel == "random":
            n = learned.sum(1)
            noise = torch.rand(g.shape, generator=ctl.gen).masked_fill(~active, -1.0)
            rank = noise.argsort(1, descending=True).argsort(1)
            sel = (rank < n.unsqueeze(1)) & active
        else:
            raise ValueError(ctl.sel)
        if ctl.tf_prob > 0 and ctl.rng is not None:
            use = torch.tensor([ctl.rng.random() < ctl.tf_prob for _ in range(g.shape[0])]).unsqueeze(1)
            sel = torch.where(use, (pg["need"] > 0) & active, sel)
        return sel

    # ---- forward -----------------------------------------------------------------------
    def forward(self, batch: dict[str, Any], read: bool = True, write: bool = True, hook: Hook | None = None,
                detach_store: bool = False, ctl: Ctl | None = None) -> tuple[list[Tensor], dict[str, Any]]:
        ctl = ctl or Ctl()
        B = batch["B"]
        rows = torch.arange(B)
        d = self.role.embedding_dim
        store = KeyedStore.empty(B, KEY_DIM, d if self.persist else self.record_dim)
        remaining = ctl.budget.clone().float() if ctl.budget is not None else None
        used = torch.zeros(B)
        out = {k: [] for k in ("logits", "V_steps", "hits", "store_sizes", "halt_logits", "gate_logits",
                               "steps", "sel", "sel_gold", "pages")}
        for t, pg in enumerate(batch["turns"]):
            if hook is not None:
                store = hook(t, store, pg)
            active = pg["active"]
            V0 = self.role(pg["role"]) * active.unsqueeze(-1)
            hit = torch.zeros_like(active, dtype=torch.bool)
            if (self.use_store or self.persist) and read:
                pay, hit = store.read(pg["key"], active)
                inj = self.carry_inj if self.persist else self.read_inj
                V0 = V0 + inj(pay) * hit.unsqueeze(-1)
            # number of steps to run
            if ctl.halt == "gold":
                s = pg["t_star"].clone()
                if ctl.jitter and ctl.rng is not None:
                    s = s + torch.tensor([ctl.rng.randint(0, ctl.jitter) for _ in range(B)])
                T = int(s.max())
            elif ctl.halt == "fixed":
                s = (ctl.fixed_steps if torch.is_tensor(ctl.fixed_steps)
                     else torch.full((B,), int(ctl.fixed_steps))).clone().long()
                T = int(s.max())
            else:
                T = ctl.t_max
            page = self._run_page(V0, pg["adj"], active, T)
            Vs = page["V_steps"]
            stack = torch.stack(Vs)                                           # [T, B, N, d]
            hl = self._page_halt(page, stack, active)                         # [T, B]
            if ctl.halt == "learned":
                done = hl > 0
                s = ((done.cumsum(0) == 0).sum(0) + 1).long()               # first step with p > 0.5 (T if never)
            s = s.clamp(min=ctl.persist_floor, max=T)
            if remaining is not None:
                s = torch.minimum(s, remaining.clamp(min=ctl.persist_floor).long())
                remaining = remaining - s
            used = used + s
            V = stack[s - 1, rows]                                            # [B, N, d]
            has_root = (pg["root_slot"] >= 0).to(V.dtype).unsqueeze(-1)
            hr = V[rows, pg["root_slot"].clamp(min=0)] * has_root
            h0, h1 = V[rows, pg["opt0"]], V[rows, pg["opt1"]]
            out["logits"].append(self.decoder(torch.cat([hr, h0, h1, hr - h0, hr - h1], -1)))
            out["V_steps"].append(Vs)
            out["hits"].append(hit)
            out["halt_logits"].append(hl)
            out["steps"].append(s)
            g = self._page_gate(page, V, s, rows)
            out["pages"].append(page)
            out["gate_logits"].append(g)
            if self.persist and write:
                store = KeyedStore(pg["key"], V, active > 0, torch.full_like(active, t, dtype=torch.long))
                if detach_store:
                    store = store.detached()
            elif self.use_store and write:
                sel = self._select(g, pg, ctl, self.cap)
                out["sel"].append(sel)
                out["sel_gold"].append(pg["need"] > 0)
                pay = self.write_proj(V) * torch.sigmoid(g).unsqueeze(-1)
                store = store.write(pg["key"], pay, sel, t, cap=self.cap, score=g)
                if detach_store:
                    store = store.detached()
            out["store_sizes"].append(store.count())
        self.set_steps(T_MAX)
        info = {"V_steps": out["V_steps"], "store": store, "hits": out["hits"], "store_sizes": out["store_sizes"],
                "halt_logits": out["halt_logits"], "gate_logits": out["gate_logits"], "steps": out["steps"],
                "pages": out["pages"], "steps_used": used, "sel": out["sel"], "sel_gold": out["sel_gold"]}
        return out["logits"], info

    # ---- losses ------------------------------------------------------------------------
    @staticmethod
    def halt_loss(info: dict[str, Any], batch: dict[str, Any]) -> Tensor:
        """Per-step BCE: the page is "done" at step t iff t >= t_star (gold fixed point)."""
        tot, n = 0.0, 0
        for hl, pg in zip(info["halt_logits"], batch["turns"]):
            T = hl.shape[0]
            tgt = (torch.arange(1, T + 1).unsqueeze(1) >= pg["t_star"].unsqueeze(0)).float()
            tot = tot + F.binary_cross_entropy_with_logits(hl, tgt, reduction="sum")
            n += tgt.numel()
        return tot / max(n, 1)

    @staticmethod
    def gate_loss(info: dict[str, Any], batch: dict[str, Any], pos_weight: float = 3.0) -> Tensor:
        """W2 labels: write the exit portals that the root reaches."""
        tot, n = 0.0, 0.0
        pw = torch.tensor(pos_weight)
        for g, pg in zip(info["gate_logits"], batch["turns"]):
            w = pg["active"]
            tot = tot + (F.binary_cross_entropy_with_logits(g, pg["need"], pos_weight=pw, reduction="none") * w).sum()
            n += float(w.sum())
        return tot / max(n, 1.0)
