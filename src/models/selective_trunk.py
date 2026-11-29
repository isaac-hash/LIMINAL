"""Stage 7F "trunk": one shared MLP trunk ("what matters") and one linear output per decision."""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from src.models.selective_base import DECISIONS, SEND_BIAS, WRITE_BIAS, SelectiveReasoner

TRUNK_WIDTH = 48
BIAS = {"send": SEND_BIAS, "write": WRITE_BIAS, "halt": 0.0}


class SharedTrunk(SelectiveReasoner):
    def _build_heads(self, d: int) -> None:
        self.trunk = nn.Sequential(nn.Linear(2 * d, TRUNK_WIDTH), nn.ReLU())
        self.outputs = nn.ModuleDict({k: nn.Linear(TRUNK_WIDTH, 1) for k in DECISIONS})
        for k in DECISIONS:
            nn.init.constant_(self.outputs[k].bias, BIAS[k])

    def score_slots(self, x: Tensor) -> dict[str, Tensor]:
        h = self.trunk(x)
        return {k: self.outputs[k](h).squeeze(-1) for k in DECISIONS}
