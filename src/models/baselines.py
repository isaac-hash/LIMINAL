"""Stage 5 baseline processors (see results/official/stage5_baselines/PROPOSAL.md).

Each processor replaces only LIMINAL's ``LatentWorkspace``. The encoder, the
edges ``E_0`` built from the facts, the query readout, the decoder, the
reachability probe and the training loop are all shared. Every processor uses
the same interface as ``LatentWorkspace``::

    h_final, info = processor(V_0, E_0=E_0, A_0=slot_mask)

``info`` carries ``V_final``, ``V_steps`` (differentiable post-step states, used
by the reach probe), ``V_at_step`` (detached, used by halting and analysis) and
``trajectory``.

Kinds (``ModelConfig.processor``):

* ``gin``              v' = LN(v + MLP((1+eps) v + AGG_{j in N(i)} v_j)),
                       AGG = masked sum or max (``ModelConfig.aggregation``).
* ``gat``              v' = LN(v + W_o [multi-head attention over N(i) and i itself]).
* ``slot_transformer`` pre-LN transformer layer over the active slots. It gets
                       **no edges**: its only graph information is what the encoder
                       wrote into ``V_0``.

The neighbour set N(i) is ``{j : E_0[i, j] > 0}``, exactly the senders LIMINAL's
edge-gated message passing uses (same message direction).

``processor_tied=True`` reuses one layer for ``config.reasoning_steps`` steps, so
T can be changed at inference. ``processor_tied=False`` stacks
``processor_layers`` separate layers, and the step count is fixed to that.
``processor_width`` sets the hidden size; :func:`auto_width` picks it to match a
parameter budget.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

PROCESSOR_KINDS = ("gin", "gat", "slot_transformer")


def _neighbours(E_0: Tensor | None, B: int, N: int, device) -> Tensor:
    if E_0 is None:
        return torch.zeros(B, N, N, dtype=torch.bool, device=device)
    return E_0[..., 0] > 0                                     # [B, N(recv i), N(send j)]


class GINLayer(nn.Module):
    def __init__(self, d: int, width: int, aggregation: str):
        super().__init__()
        if aggregation not in ("sum", "max"):
            raise ValueError(f"aggregation must be sum or max, got {aggregation!r}")
        self.aggregation = aggregation
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, V: Tensor, nbr: Tensor, active: Tensor, w: Tensor | None = None) -> Tensor:
        """``w`` [B, N, N] (optional, Stage 6 soft GIN): each sender's state is scaled
        by its soft edge weight before aggregation, ``max_j (w_ij * v_j)``."""
        m = nbr.unsqueeze(-1)                                   # [B, N, N, 1]
        Vj = V.unsqueeze(1)                                     # [B, 1, N, d]
        if w is not None:
            Vj = Vj * w.unsqueeze(-1)                           # [B, N, N, d]
        if self.aggregation == "sum":
            agg = (Vj * m).sum(2)
        else:
            agg = Vj.expand(-1, V.shape[1], -1, -1).masked_fill(~m, float("-inf")).max(2).values
            agg = torch.where(nbr.any(2, keepdim=True), agg, torch.zeros_like(agg))
        out = self.norm(V + self.mlp((1 + self.eps) * V + agg))
        return out * active.unsqueeze(-1)


class GATLayer(nn.Module):
    def __init__(self, d: int, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("processor_width must be divisible by processor_heads")
        self.h, self.dh = heads, width // heads
        self.W = nn.Linear(d, width, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.out = nn.Linear(width, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, V: Tensor, nbr: Tensor, active: Tensor) -> Tensor:
        B, N, _ = V.shape
        Z = self.W(V).view(B, N, self.h, self.dh)                # [B, N, H, dh]
        s_i = (Z * self.a_dst).sum(-1)                           # [B, N, H] receiver term
        s_j = (Z * self.a_src).sum(-1)                           # [B, N, H] sender term
        logits = F.leaky_relu(s_i.unsqueeze(2) + s_j.unsqueeze(1), 0.2)   # [B, Ni, Nj, H]
        eye = torch.eye(N, dtype=torch.bool, device=V.device).unsqueeze(0)
        mask = (nbr | eye).unsqueeze(-1)                         # self loop always allowed
        att = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=2)
        msg = torch.einsum("bijh,bjhd->bihd", att, Z).reshape(B, N, -1)
        return self.norm(V + self.out(F.elu(msg))) * active.unsqueeze(-1)


class SlotTransformerLayer(nn.Module):
    """Pre-LN transformer layer over active slots. Ignores the adjacency."""

    def __init__(self, d: int, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("processor_width must be divisible by processor_heads")
        self.h, self.dh = heads, width // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * width)
        self.proj = nn.Linear(width, d)
        self.ff = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, d))

    def forward(self, V: Tensor, nbr: Tensor, active: Tensor) -> Tensor:
        B, N, _ = V.shape
        q, k, v = self.qkv(self.ln1(V)).view(B, N, 3, self.h, self.dh).unbind(2)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / self.dh ** 0.5
        key_ok = (active > 0).view(B, 1, 1, N)
        att = torch.softmax(logits.masked_fill(~key_ok, float("-inf")), -1)
        att = torch.nan_to_num(att)                              # rows of an all-empty example
        y = torch.einsum("bhij,bjhd->bihd", att, v).reshape(B, N, -1)
        V = V + self.proj(y)
        V = V + self.ff(self.ln2(V))
        return V * active.unsqueeze(-1)


def make_layer(kind: str, d: int, width: int, aggregation: str, heads: int) -> nn.Module:
    if kind == "gin":
        return GINLayer(d, width, aggregation)
    if kind == "gat":
        return GATLayer(d, width, heads)
    if kind == "slot_transformer":
        return SlotTransformerLayer(d, width, heads)
    raise ValueError(f"processor must be one of {PROCESSOR_KINDS} (or 'liminal'), got {kind!r}")


class BaselineProcessor(nn.Module):
    def __init__(self, config, soft_edges: bool = False):
        super().__init__()
        self.config = config
        kind = config.processor
        # Stage 6 (learned edges): E_0[..., 0] in [0, 1] is a soft edge weight. The
        # neighbours are the senders with E > 0, and GIN scales them by E.
        self.soft_edges = bool(soft_edges)
        if self.soft_edges and kind != "gin":
            raise ValueError("soft_edges is implemented for the gin processor only")
        self.kind = kind
        self.tied = bool(config.processor_tied)
        width = int(config.processor_width)
        if width <= 0:
            raise ValueError("processor_width must be set (see auto_width)")
        n_layers = 1 if self.tied else int(config.processor_layers)
        self.layers = nn.ModuleList(
            make_layer(kind, config.latent_dim, width, config.aggregation, config.processor_heads)
            for _ in range(n_layers))

    @property
    def num_steps(self) -> int:
        return int(self.config.reasoning_steps) if self.tied else len(self.layers)

    def forward(self, V_0: Tensor, E_0: Tensor | None = None, A_0: Tensor | None = None,
                workspace=None) -> tuple[Tensor, dict[str, Any]]:
        B, N, _ = V_0.shape
        nbr = (torch.zeros(B, N, N, dtype=torch.bool, device=V_0.device)
               if self.kind == "slot_transformer" else _neighbours(E_0, B, N, V_0.device))
        active = A_0 if A_0 is not None else torch.ones(B, N, device=V_0.device, dtype=V_0.dtype)
        w = E_0[..., 0].clamp(0.0, 1.0) if (self.soft_edges and E_0 is not None) else None
        V = V_0
        V_steps, V_at_step, trajectory = [], [], [V_0.detach()]
        for t in range(self.num_steps):
            layer = self.layers[0] if self.tied else self.layers[t]
            V = layer(V, nbr, active) if w is None else layer(V, nbr, active, w)
            V_steps.append(V)
            V_at_step.append(V.detach().clone())
            trajectory.append(V.detach())
        info = {"V_final": V, "V_steps": V_steps, "V_at_step": V_at_step, "trajectory": trajectory,
                "A_final": active, "E_final": E_0}
        denom = active.sum(1, keepdim=True).clamp(min=1.0)
        h_final = (V * active.unsqueeze(-1)).sum(1) / denom
        return h_final, info


def processor_params(kind: str, d: int, width: int, tied: bool, layers: int,
                     aggregation: str = "max", heads: int = 4) -> int:
    n = 1 if tied else layers
    layer = make_layer(kind, d, width, aggregation, heads)
    return n * sum(p.numel() for p in layer.parameters())


def auto_width(kind: str, d: int, tied: bool, layers: int, target: int,
               aggregation: str = "max", heads: int = 4) -> int:
    """Width (a multiple of ``heads``) whose processor parameter count is closest to ``target``."""
    best = None
    for w in range(heads, 2049, heads):
        p = processor_params(kind, d, w, tied, layers, aggregation, heads)
        if best is None or abs(p - target) < abs(best[1] - target):
            best = (w, p)
        if p > target:
            break
    return best[0]
