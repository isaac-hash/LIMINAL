"""Stage 7E component-swap processors (see results/official/stage7_workspace/SUMMARY.md, 7E).

LIMINAL's layer and the tied GIN-max layer differ in two places, which this module crosses so each can be
tested alone (everything else, including max aggregation, soft edge weights, tied steps and the interface, is shared):

                      update = GRU cell (gated, no norm)      update = residual MLP + LayerNorm
  message = pairwise  **LIMINAL** (MessagePassingLayer)       ``hyb_pair_ln``  (this module)
  message = raw v_j   ``hyb_raw_gru``  (this module)          **GIN-max** (BaselineProcessor)

* pairwise message: m_ij = phi([v_i, v_j, e_ij]) * w_ij * s, max over neighbours (as LIMINAL, sparse over neighbour pairs).
* raw message:      m_ij = w_ij * v_j, max over neighbours (as GIN-max).
* GRU update:       v_i' = GRUCell(m_i, v_i)        (as LIMINAL)
* residual + LN:    v_i' = LN(v_i + MLP((1+eps) v_i + m_i))   (as GIN-max)
Interface = ``BaselineProcessor``: ``h_final, info = proc(V_0, E_0=E, A_0=active)``.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

HYBRIDS = {"hyb_raw_gru": ("raw", "gru"), "hyb_pair_ln": ("pair", "resln")}
HYB_WIDTH = 200       # residual-MLP width of hyb_pair_ln: processor params ~ LIMINAL's 38.5k


class HybridLayer(nn.Module):
    def __init__(self, d: int, message: str, update: str, hidden: int = 64, width: int = HYB_WIDTH):
        super().__init__()
        self.message, self.update_kind = message, update
        if message == "pair":
            self.msg_mlp = nn.Sequential(nn.Linear(2 * d + 1, hidden), nn.ReLU(), nn.Linear(hidden, d))
            self.gate_scale = nn.Parameter(torch.zeros(1))
            self.gate_bias = nn.Parameter(torch.zeros(1))
        if update == "gru":
            self.gru = nn.GRUCell(d, d)
        else:
            self.eps = nn.Parameter(torch.zeros(1))
            self.mlp = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, d))
            self.norm = nn.LayerNorm(d)

    def forward(self, V: Tensor, E: Tensor, active: Tensor) -> Tensor:
        B, N, d = V.shape
        w = E.clamp(0.0, 1.0)                                    # soft edge weight, [B, recv, send]
        nb = (w > 0) & (active.unsqueeze(1) > 0)
        has_any = nb.any(2, keepdim=True)
        if self.message == "raw":
            Vj = V.unsqueeze(1) * w.unsqueeze(-1)                # [B, N, N, d]
            agg = Vj.masked_fill(~nb.unsqueeze(-1), float("-inf")).max(2).values
            agg = torch.where(has_any, agg, torch.zeros_like(agg))
        else:
            bi, ii, jj = nb.nonzero(as_tuple=True)
            strength = E[bi, ii, jj].clamp(min=0.0)
            weight = strength / (1.0 + strength)
            scale = F.softplus(self.gate_scale) + F.softplus(self.gate_bias)
            x = torch.cat([V[bi, ii], V[bi, jj], E[bi, ii, jj].unsqueeze(-1)], -1)
            msg = self.msg_mlp(x) * weight.unsqueeze(-1) * scale
            row = (bi * N + ii).unsqueeze(-1).expand(-1, d)
            agg = V.new_full((B * N, d), float("-inf")).scatter_reduce(0, row, msg, "amax", include_self=True)
            agg = torch.where(has_any.reshape(B * N, 1), agg, torch.zeros_like(agg)).reshape(B, N, d)
        if self.update_kind == "gru":
            out = self.gru(agg.reshape(B * N, d), V.reshape(B * N, d)).reshape(B, N, d)
        else:
            out = self.norm(V + self.mlp((1 + self.eps) * V + agg))
        return out * active.unsqueeze(-1)


class HybridProcessor(nn.Module):
    def __init__(self, config, kind: str):
        super().__init__()
        self.config, self.kind = config, kind
        message, update = HYBRIDS[kind]
        self.layer = HybridLayer(config.latent_dim, message, update)

    @property
    def num_steps(self) -> int:
        return int(self.config.reasoning_steps)

    def forward(self, V_0: Tensor, E_0: Tensor | None = None, A_0: Tensor | None = None,
                workspace=None) -> tuple[Tensor, dict[str, Any]]:
        B, N, _ = V_0.shape
        active = A_0 if A_0 is not None else torch.ones(B, N, device=V_0.device, dtype=V_0.dtype)
        E = E_0[..., 0] if E_0 is not None else torch.zeros(B, N, N, device=V_0.device, dtype=V_0.dtype)
        V = V_0
        V_steps, V_at_step, trajectory = [], [], [V_0.detach()]
        for _ in range(self.num_steps):
            V = self.layer(V, E, active)
            V_steps.append(V)
            V_at_step.append(V.detach().clone())
            trajectory.append(V.detach())
        info = {"V_final": V, "V_steps": V_steps, "V_at_step": V_at_step, "trajectory": trajectory,
                "A_final": active, "E_final": E_0}
        h_final = (V * active.unsqueeze(-1)).sum(1) / active.sum(1, keepdim=True).clamp(min=1.0)
        return h_final, info
