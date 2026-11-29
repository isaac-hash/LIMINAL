"""Stage 7F, version "separate": three independent MLPs, one per decision (no shared parameters)."""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from src.models.selective_base import DECISIONS, SEND_BIAS, WRITE_BIAS, SelectiveReasoner

HIDDEN = 16
BIAS = {"send": SEND_BIAS, "write": WRITE_BIAS, "halt": 0.0}


class SeparateSignals(SelectiveReasoner):
    def _build_heads(self, d: int) -> None:
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(2 * d, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
                                    for k in DECISIONS})
        for k, b in BIAS.items():
            nn.init.constant_(self.heads[k][2].bias, b)

    def score_slots(self, x: Tensor) -> dict[str, Tensor]:
        return {k: h(x).squeeze(-1) for k, h in self.heads.items()}
