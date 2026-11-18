"""Stage 7A paged model: a bounded latent graph that reasons page by page, with a
key-addressed external store carrying what it found from one page to the next.

Per page (turn):
    V_0[i] = role(i) + read_i          role: none / root / option
             read_i = inject(payload of slot i's own record), 0 when it has none
    V_T    = processor(V_0, E)         the Stage 4e recipe: tied, max aggregation, edge
                                       gating; E is the page's adjacency (given facts)
    answer = decoder([root, opt0, opt1, root-opt0, root-opt1])   root = 0 when the root is
                                       not on the page (it only is on page 0)
    write  : payload_i = project(V_T[i]) for the selected slots

7A write policy (scripted): **every slot of the page is written**. Selection is not
learned yet (7B) and, deliberately, it does not depend on any label: whether a record
exists says nothing about reachability, so "the root reaches this entity" has to be put
in the payload by the model's own reasoning, read back, and used.

Learned: role embeddings, processor, payload projection, read injection, decoder, reach
probe. Given: entity keys and exact key lookup (``KeyedStore``), page adjacency.
Off in 7A: activity gate, halting, persistence, edge adapter.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.prosqa_paged_batch import KEY_DIM
from src.models.baselines import BaselineProcessor
from src.models.decoder import Decoder
from src.models.keyed_store import KeyedStore
from src.models.latent_workspace import LatentWorkspace
from src.models.message_passing import MessagePassingLayer
from src.models.hybrid_processor import HYBRIDS, HybridProcessor
from src.models.text_model import GIN_WIDTH, PROCESSORS

PAGED_PROCESSORS = PROCESSORS + tuple(HYBRIDS)

Hook = Callable[[int, KeyedStore, dict[str, Any]], KeyedStore]


class PagedReasoner(nn.Module):
    def __init__(self, cfg, processor: str = "liminal", record_dim: int = 16, use_store: bool = True):
        super().__init__()
        if processor not in PAGED_PROCESSORS:
            raise ValueError(f"processor must be one of {PAGED_PROCESSORS}, got {processor!r}")
        self.processor_kind = processor
        self.record_dim = record_dim
        self.use_store = use_store            # False: the memoryless model (lower bound / learned leak probe)
        d = cfg.latent_dim
        self.role = nn.Embedding(3, d)
        if processor == "liminal":
            self.cfg = cfg
            self.workspace = LatentWorkspace(cfg)
            for mod in self.workspace.modules():
                if isinstance(mod, MessagePassingLayer):
                    mod.sparse_messages = True     # same function as the dense path (tested), faster
        elif processor in HYBRIDS:
            self.cfg = dataclasses.replace(cfg, processor="gin", processor_tied=True,
                                           processor_width=GIN_WIDTH, aggregation="max")
            self.workspace = HybridProcessor(self.cfg, processor)
        else:
            self.cfg = dataclasses.replace(cfg, processor="gin", processor_tied=True,
                                           processor_width=GIN_WIDTH, aggregation="max")
            self.workspace = BaselineProcessor(self.cfg, soft_edges=True)
        self.write_proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, record_dim))
        self.read_inj = nn.Sequential(nn.Linear(record_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.decoder = Decoder(latent_dim=d, hidden_dim=cfg.decoder_hidden_dim, num_classes=2, input_dim=5 * d)
        self.reach_head = nn.Linear(d, 1)

    @property
    def reasoning_steps(self) -> int:
        return int(self.workspace.config.reasoning_steps)

    def set_steps(self, steps: int) -> None:
        object.__setattr__(self.workspace.config, "reasoning_steps", int(steps))

    def param_groups(self) -> dict[str, int]:
        def n(mods):
            return sum(p.numel() for m in mods for p in m.parameters())
        return {"role": n([self.role]), "processor": n([self.workspace]),
                "store_io": n([self.write_proj, self.read_inj]),
                "readout": n([self.decoder, self.reach_head]),
                "total": sum(p.numel() for p in self.parameters())}

    def forward(self, batch: dict[str, Any], read: bool = True, write: bool = True,
                hook: Hook | None = None, detach_store: bool = False) -> tuple[list[Tensor], dict[str, Any]]:
        """Returns per-turn logits [B, 2] and info (``V_steps`` per turn, final store, read hits).

        ``hook(t, store, turn)`` may replace the store just before turn ``t`` reads it
        (workspace tests). ``read`` / ``write`` switch the two directions off."""
        B = batch["B"]
        store = KeyedStore.empty(B, KEY_DIM, self.record_dim)
        rows = torch.arange(B)
        logits_all, steps_all, hits_all, sizes = [], [], [], []
        for t, pg in enumerate(batch["turns"]):
            if hook is not None:
                store = hook(t, store, pg)
            active = pg["active"]
            V0 = self.role(pg["role"]) * active.unsqueeze(-1)
            hit = torch.zeros_like(active, dtype=torch.bool)
            if self.use_store and read:
                pay, hit = store.read(pg["key"], active)
                V0 = V0 + self.read_inj(pay) * hit.unsqueeze(-1)
            _, info = self.workspace(V0, E_0=pg["adj"].unsqueeze(-1), A_0=active)
            V = info["V_final"]
            has_root = (pg["root_slot"] >= 0).to(V.dtype).unsqueeze(-1)
            hr = V[rows, pg["root_slot"].clamp(min=0)] * has_root
            h0, h1 = V[rows, pg["opt0"]], V[rows, pg["opt1"]]
            logits_all.append(self.decoder(torch.cat([hr, h0, h1, hr - h0, hr - h1], -1)))
            steps_all.append(info["V_steps"])
            hits_all.append(hit)
            if self.use_store and write:
                store = store.write(pg["key"], self.write_proj(V), active, t)
                if detach_store:
                    store = store.detached()
            sizes.append(store.count())
        return logits_all, {"V_steps": steps_all, "store": store, "hits": hits_all, "store_sizes": sizes}

    # ---- losses ----------------------------------------------------------------------------
    @staticmethod
    def answer_loss(logits_all: list[Tensor], batch: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
        """Mean CE over the turns that have a question. Returns (loss, n_correct, n_questions)."""
        lg = torch.cat(logits_all)
        has = torch.cat([pg["has_q"] for pg in batch["turns"]])
        lab = torch.cat([pg["label"] for pg in batch["turns"]])
        loss = F.cross_entropy(lg[has], lab[has]) if has.any() else lg.sum() * 0
        return loss, (lg[has].argmax(-1) == lab[has]).sum(), has.sum()

    @staticmethod
    @torch.no_grad()
    def reach_targets(adj: Tensor, r0: Tensor, steps: int) -> Tensor:
        """r_t[i] = r_{t-1}[i] or any_j(adj[i, j] and r_{t-1}[j]), from the page's reached sources."""
        a = adj > 0.5
        r = r0 > 0.5
        out = []
        for _ in range(steps):
            r = r | (a & r.unsqueeze(1)).any(2)
            out.append(r)
        return torch.stack(out).float()

    def reach_loss(self, info: dict[str, Any], batch: dict[str, Any]) -> Tensor:
        """W1: per-step reach probe on every slot of every page. Labels come from the gold
        graph (which sources the root reaches, then propagation inside the page)."""
        tot, den = 0.0, 0.0
        for pg, V_steps in zip(batch["turns"], info["V_steps"]):
            tgt = self.reach_targets(pg["adj"], pg["r0"], len(V_steps))
            lg = self.reach_head(torch.stack(V_steps)).squeeze(-1)             # [T, B, N]
            w = pg["active"].unsqueeze(0).expand_as(lg)
            tot = tot + (F.binary_cross_entropy_with_logits(lg, tgt, reduction="none") * w).sum()
            den = den + w.sum()
        return tot / den.clamp(min=1.0)
