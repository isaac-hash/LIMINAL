"""Stage 7F, version "shared": one scalar score per slot drives send, write and halt.

    u_i = MLP(x_i),   logit_k(i) = softplus(a_k) * u_i + b_k,   k in {send, write, halt}

Every decision is increasing in the same score, so the three can differ only in threshold
(-b_k / softplus(a_k)) and scale. With a single threshold, "stop when no slot scores high" and "write the
slots that still matter at the stopping step" contradict each other; a write threshold below the halt
threshold allows both.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.selective_base import DECISIONS, SEND_BIAS, WRITE_BIAS, SelectiveReasoner

HIDDEN = 48
BIAS = {"send": SEND_BIAS, "write": WRITE_BIAS, "halt": 0.0}


class SharedSignal(SelectiveReasoner):
    def _build_heads(self, d: int) -> None:
        self.score = nn.Sequential(nn.Linear(2 * d, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        inv = math.log(math.e - 1.0)                                    # softplus(inv) = 1
        self.a = nn.ParameterDict({k: nn.Parameter(torch.tensor(inv)) for k in DECISIONS})
        self.b = nn.ParameterDict({k: nn.Parameter(torch.tensor(BIAS[k])) for k in DECISIONS})

    def score_slots(self, x: Tensor) -> dict[str, Tensor]:
        u = self.score(x).squeeze(-1)
        return {k: F.softplus(self.a[k]) * u + self.b[k] for k in DECISIONS}

    def thresholds(self) -> dict[str, float]:
        """Score level above which each decision is "on" (write must stay below halt to stop and still write)."""
        return {k: float((-self.b[k] / F.softplus(self.a[k])).detach()) for k in DECISIONS}
