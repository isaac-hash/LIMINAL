"""The opt-in sparse message path equals the dense path (values and gradients)."""
import copy

import pytest
import torch

from src.models.message_passing import MessagePassingLayer


@pytest.mark.parametrize("aggregation", ["max", "sum"])
@pytest.mark.parametrize("inject", [False, True])
def test_sparse_equals_dense(aggregation, inject):
    torch.manual_seed(0)
    B, N, d = 3, 9, 16
    dense = MessagePassingLayer(d, edge_dim=1, hidden_dim=24, edge_gating=True, aggregation=aggregation,
                                input_injection=inject)
    sparse = copy.deepcopy(dense)
    sparse.sparse_messages = True
    V = torch.randn(B, N, d)
    E = torch.rand(B, N, N, 1) * (torch.rand(B, N, N, 1) < 0.3)          # soft weights, 70% zero
    E[0, 2] = 0.0                                                          # a receiver with no neighbour
    A = (torch.rand(B, N) > 0.2).float()
    V0 = torch.randn(B, N, d) if inject else None
    outs, grads = [], []
    for m in (dense, sparse):
        Vi, Ei = V.clone().requires_grad_(), E.clone().requires_grad_()
        y = m(Vi, Ei, A, V0=V0)
        (y * torch.linspace(-1, 1, d)).sum().backward()
        outs.append(y.detach())
        grads.append([Vi.grad, Ei.grad] + [p.grad for p in m.parameters()])
    assert torch.allclose(outs[0], outs[1], atol=1e-5)
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5)


def test_sparse_is_off_by_default():
    m = MessagePassingLayer(8, edge_gating=True, aggregation="max")
    assert not getattr(m, "sparse_messages", False)
