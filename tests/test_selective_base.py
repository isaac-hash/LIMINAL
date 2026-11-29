"""Stage 7F base: a closed sender must equal a removed edge, on every version and processor."""
import copy

import pytest
import torch

from scripts.train_budgeted import build
from src.models.selective_base import VERSIONS


def _graph():
    torch.manual_seed(0)
    V0 = torch.randn(2, 7, 64)
    adj = (torch.rand(2, 7, 7) < 0.4).float() * (1 - torch.eye(7))
    adj[:, 0, 1:4] = 1                                   # receiver 0 hears from 1, 2, 3
    return V0, adj, torch.ones(2, 7)


def _force(model, closed):
    def score(x):
        send = torch.full(x.shape[:2], 5.0)
        send[:, closed] = -0.01                          # barely below the threshold
        return {"send": send, "write": send, "halt": send}
    model.score_slots = score


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("processor", ["liminal", "gin_soft", "hyb_raw_gru", "hyb_pair_ln"])
def test_closed_sender_is_a_removed_edge(version, processor):
    m = build(processor, 0, version=version).eval()
    V0, adj, act = _graph()
    _force(m, 2)
    with torch.no_grad():
        got = m._run_page(V0, adj, act, 5)["V_steps"][-1]
        cut = adj.clone()
        cut[:, :, 2] = 0
        m.send_open = True
        want = m._run_page(V0, cut, act, 5)["V_steps"][-1]
        full = m._run_page(V0, adj, act, 5)["V_steps"][-1]
    assert torch.allclose(got, want, atol=1e-5)
    assert (full - want).abs().max() > 1e-3              # the edge mattered


@pytest.mark.parametrize("version", VERSIONS)
def test_gate_is_binary_same_in_train_and_eval_and_count_survives_copy(version):
    m = build("liminal", 0, version=version)
    V0, adj, act = _graph()
    with torch.no_grad():
        a = m.train()._run_page(V0, adj, act, 4)
        m.tau = 0.3                                       # temperature must not change the forward pass
        b = m.eval()._run_page(V0, adj, act, 4)
    assert torch.allclose(a["V_steps"][-1], b["V_steps"][-1], atol=1e-5)
    assert (a["send"].round() - a["send"]).abs().max() < 1e-6
    assert copy.deepcopy(m).control_params() == m.control_params() > 6000


def test_equal_budgets_and_biases():
    ms = {v: build("liminal", 0, version=v) for v in VERSIONS}
    n = [m.control_params() for m in ms.values()]
    assert max(n) - min(n) < 150
    x = ms["separate"].heads
    assert x["halt"][2].bias.item() == 0 and x["send"][2].bias.item() == 3 and x["write"][2].bias.item() == 2
