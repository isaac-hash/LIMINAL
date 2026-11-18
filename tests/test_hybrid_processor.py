import pytest
import torch

from scripts.train_budgeted import build
from src.models.hybrid_processor import HYBRIDS, HybridProcessor


@pytest.mark.parametrize("kind", list(HYBRIDS))
def test_hybrid_forward_and_edges_matter(kind):
    m = build(kind, 0)
    assert isinstance(m.workspace, HybridProcessor)
    B, N, d = 2, 6, 64
    V0 = torch.randn(B, N, d)
    A = torch.ones(B, N)
    E = torch.zeros(B, N, N, 1)
    E[:, 1, 0] = 1.0                                   # slot 0 sends to slot 1
    m.set_steps(3)
    _, info = m.workspace(V0, E_0=E, A_0=A)
    assert len(info["V_steps"]) == 3 and torch.isfinite(info["V_final"]).all()
    # a slot with no incoming edge only changes through its own update; the sender must influence the receiver
    V0b = V0.clone()
    V0b[:, 0] += 1.0
    _, info2 = m.workspace(V0b, E_0=E, A_0=A)
    assert (info["V_final"][:, 1] - info2["V_final"][:, 1]).abs().max() > 1e-6
    assert (info["V_final"][:, 3] - info2["V_final"][:, 3]).abs().max() < 1e-6   # unconnected slot unaffected


def test_param_counts_reported():
    n = {k: build(k, 0).param_groups()["processor"] for k in ("liminal", "gin_soft", *HYBRIDS)}
    print(n)
    assert n["liminal"] > 30_000 and all(v > 20_000 for v in n.values())
