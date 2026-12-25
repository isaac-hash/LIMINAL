"""LIMINAL processor variants for the deep-chain fix experiments (SUMMARY AH).

liminal_ln: the LIMINAL message-passing layer (message MLP, edge gating, max aggregation, GRU update) followed by a
LayerNorm on the updated node states, to stop state drift over many steps.
"""
import torch.nn as nn


class NormedMP(nn.Module):
    def __init__(self, mp, d):
        super().__init__()
        self.inner = mp
        self.ln = nn.LayerNorm(d)

    def forward(self, V, E, A, V0=None):
        return self.ln(self.inner(V, E, A, V0))


def make(W, name, steps=12):
    if name == "liminal_ln":
        m = W.Workspace("liminal", steps=steps)
        m.mp = NormedMP(m.mp, m.d)
        return m
    raise ValueError(name)
