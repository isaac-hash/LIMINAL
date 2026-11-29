"""Stage 7F: selective propagation. Shared base of the three signal designs.

Every message-passing step, each slot i gets three logits from x_i = [V_i, V_i - V_i(previous step)]:
    send   hard sender gate for the NEXT step: E_ij <- E_ij * [send_j > 0]. Straight-through: the backward pass
           uses sigmoid(send_j / tau). Same function in training and evaluation. (A soft gate does NOT silence a
           sender under max aggregation: a message of ~0 still competes in the max. Measured, see SUMMARY 7F.)
    halt   the page is done when no slot still asks to go on: page halt logit = -max_i halt_i
    write  store gate, read at the step where the page stops
The subclasses (``VERSIONS``) differ ONLY in how the three logits are produced (``_build_heads`` /
``score_slots``), with about the same number of control parameters:
    separate  three independent MLPs             selective_separate.py
    shared    one scalar score, per-decision (positive scale, threshold)   selective_shared.py
    trunk     one shared MLP trunk, three linear outputs                   selective_trunk.py
Labels are those of W2 (reach probe, halt, write gate). ``send`` has no label: it learns from the answer and
reach losses plus ``send_cost`` * mean sigmoid. A closed sender gets no task gradient itself;
the heads are shared over slots and steps, so others can reopen it. ``send_open=True`` fixes send = 1 (the control arm).
A silenced sender's old message is not cached; a receiver keeps only what its own state holds.
"""
from __future__ import annotations

import importlib
from typing import Any

import torch
from torch import Tensor

from src.models.budgeted_model import BudgetedReasoner

VERSIONS = {"separate": ("src.models.selective_separate", "SeparateSignals"),
            "shared": ("src.models.selective_shared", "SharedSignal"),
            "trunk": ("src.models.selective_trunk", "SharedTrunk")}
DECISIONS = ("send", "write", "halt")
SEND_BIAS, WRITE_BIAS = 3.0, 2.0        # start open / start writing (top-budget), as in 7B


def get_version(name: str) -> type["SelectiveReasoner"]:
    mod, cls = VERSIONS[name]
    return getattr(importlib.import_module(mod), cls)


class SelectiveReasoner(BudgetedReasoner):
    def __init__(self, cfg, processor: str = "liminal", record_dim: int = 16, use_store: bool = True,
                 cap: int = 4, persist: bool = False, send_open: bool = False):
        super().__init__(cfg, processor, record_dim=record_dim, use_store=use_store, cap=cap, persist=persist)
        del self.gate_head, self.halt_head
        self.send_open, self.tau = send_open, 1.0
        before = {id(p) for p in self.parameters()}
        self._build_heads(cfg.latent_dim)
        self._control_names = [n for n, p in self.named_parameters() if id(p) not in before]

    # ---- version-specific ----------------------------------------------------------------
    def _build_heads(self, d: int) -> None:
        raise NotImplementedError

    def score_slots(self, x: Tensor) -> dict[str, Tensor]:
        """x [B, N, 2d] -> logits {"send", "write", "halt"}, each [B, N]."""
        raise NotImplementedError

    # ---- shared --------------------------------------------------------------------------
    def control_params(self) -> int:
        own = set(self._control_names)
        return sum(p.numel() for n, p in self.named_parameters() if n in own)

    def param_groups(self) -> dict[str, int]:
        g = super(BudgetedReasoner, self).param_groups()
        g["control"] = self.control_params()
        return g

    def _run_page(self, V0: Tensor, adj: Tensor, active: Tensor, T: int) -> dict[str, Any]:
        self.set_steps(1)
        V = V0
        lg = self.score_slots(torch.cat([V0, torch.zeros_like(V0)], -1))
        Vs, halt, write, send, soft_send = [], [], [], [], []
        for _ in range(T):
            if self.send_open:
                s = soft = torch.ones_like(active)
            else:
                soft = torch.sigmoid(lg["send"] / self.tau)
                s = (lg["send"] > 0).to(soft.dtype) + soft - soft.detach()
            send.append(s)
            soft_send.append(soft)
            _, info = self.workspace(V, E_0=(adj * s.unsqueeze(1)).unsqueeze(-1), A_0=active)
            new = info["V_steps"][-1]
            lg = self.score_slots(torch.cat([new, new - V], -1))
            V = new
            Vs.append(V)
            halt.append(-lg["halt"].masked_fill(active <= 0, float("-inf")).amax(1))
            write.append(lg["write"])
        return {"V_steps": Vs, "halt": torch.stack(halt), "write": torch.stack(write),
                "send": torch.stack(send), "send_soft": torch.stack(soft_send)}

    def _page_halt(self, page: dict[str, Any], stack: Tensor, active: Tensor) -> Tensor:
        return page["halt"]

    def _page_gate(self, page: dict[str, Any], V: Tensor, s: Tensor, rows: Tensor) -> Tensor:
        return page["write"][s - 1, rows]

    @staticmethod
    def send_open_fraction(info: dict[str, Any], batch: dict[str, Any], key: str = "send_soft") -> Tensor:
        """Mean over active slots and the steps each row really ran: ``send_soft`` (loss) or ``send`` (hard, metric)."""
        tot, den = 0.0, 0.0
        for page, pg, s in zip(info["pages"], batch["turns"], info["steps"]):
            g = page[key]
            run = (torch.arange(1, g.shape[0] + 1).unsqueeze(1) <= s.unsqueeze(0)).to(g.dtype)
            w = run.unsqueeze(-1) * pg["active"].unsqueeze(0)
            tot, den = tot + (g * w).sum(), den + w.sum()
        return tot / den
