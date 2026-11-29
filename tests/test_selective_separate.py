"""Stage 7F "separate": independent send / write / halt MLPs on the selective base."""
import random

import pytest
import torch

from scripts import train_budgeted as tb
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import collate_paged
from src.models.budgeted_model import Ctl
from src.models.selective_base import DECISIONS, SEND_BIAS, WRITE_BIAS
from src.models.selective_separate import SeparateSignals

D = 64


@pytest.fixture(scope="module")
def eps():
    return [e for e in pp.generate_split(150, "bmodel", 3, 3) if e["pages"][1]["question"] and e["pages"][2]["question"]][:6]


@pytest.fixture(scope="module")
def batch(eps):
    return collate_paged(eps, key_gen=torch.Generator().manual_seed(0), mark_exits=True)


def _model(**kw):
    m = tb.build("liminal", 0, version="separate", **kw)
    assert isinstance(m, SeparateSignals)
    return m.eval()


def _v0(m, pg):
    return m.role(pg["role"]).detach() * pg["active"].unsqueeze(-1)


def _override(m, fn):
    """Replace the model's scores: fn(logits) returns an edited dict."""
    base = m.score_slots
    m.score_slots = lambda x: fn(base(x))
    return m


def _padded_page(batch):
    return max(batch["turns"], key=lambda pg: int((pg["active"] == 0).sum()))


def test_shapes(batch):
    m = _model()
    lg = m.score_slots(torch.randn(3, 7, 2 * D))
    assert set(lg) == set(DECISIONS) and all(v.shape == (3, 7) for v in lg.values())
    pg = batch["turns"][0]
    B, N = pg["active"].shape
    page = m._run_page(_v0(m, pg), pg["adj"], pg["active"], 5)
    assert len(page["V_steps"]) == 5 and page["V_steps"][0].shape == (B, N, D)
    assert page["halt"].shape == (5, B)
    assert page["write"].shape == page["send"].shape == (5, B, N)
    logits, info = m(batch, ctl=Ctl(halt="gold"))
    assert all(lo.shape == (B, 2) for lo in logits)
    assert info["store"].size <= m.cap


def test_param_count_bias_and_no_sharing():
    m = _model()
    per_head = (2 * D * 16 + 16) + (16 + 1)
    assert m.control_params() == 3 * per_head == 6243
    g = m.param_groups()
    assert g["control"] == 6243 and g["total"] == sum(v for k, v in g.items() if k != "total")
    ids = [id(p) for k in DECISIONS for p in m.heads[k].parameters()]
    assert len(set(ids)) == len(ids) and set(ids) == {id(p) for n, p in m.named_parameters() if n in m._control_names}
    assert m.heads["send"][2].bias.item() == SEND_BIAS and m.heads["write"][2].bias.item() == WRITE_BIAS
    x = torch.randn(4, 9, 2 * D, generator=torch.Generator().manual_seed(0))
    for k in DECISIONS:
        m.zero_grad(set_to_none=True)
        m.score_slots(x)[k].sum().backward()
        for j in DECISIONS:
            grads = [p.grad for p in m.heads[j].parameters()]
            if j == k:
                assert all(gr is not None and gr.abs().sum() > 0 for gr in grads)
            else:
                assert all(gr is None for gr in grads)


def test_send_open_equals_workspace(batch):
    m = _model(send_open=True)
    for pg in batch["turns"]:
        V0 = _v0(m, pg)
        page = m._run_page(V0, pg["adj"], pg["active"], 7)
        assert (page["send"] == 1).all()
        m.set_steps(7)
        ref = m.workspace(V0, E_0=pg["adj"].unsqueeze(-1), A_0=pg["active"])[1]["V_steps"]
        assert torch.allclose(torch.stack(page["V_steps"]), torch.stack(ref), atol=1e-6)


def test_padded_slots_cannot_affect_halt(batch):
    pg = _padded_page(batch)
    pad = pg["active"] == 0
    assert pad.any()
    m = _model()
    V0 = _v0(m, pg)
    ref = m._run_page(V0, pg["adj"], pg["active"], 5)["halt"]
    assert torch.isfinite(ref).all()
    # the padded slots' own scores
    _override(m, lambda lg: {**lg, "halt": lg["halt"].masked_fill(pad, 1e6)})
    assert torch.equal(m._run_page(V0, pg["adj"], pg["active"], 5)["halt"], ref)
    # an active slot's score does matter (the override is not a no-op)
    m = _override(_model(), lambda lg: {**lg, "halt": lg["halt"].masked_fill(~pad, 1e6)})
    assert (m._run_page(V0, pg["adj"], pg["active"], 5)["halt"] == -1e6).all()
    # the padded slots' states
    m = _model()
    noise = torch.randn(V0.shape, generator=torch.Generator().manual_seed(1)) * 50
    page = m._run_page(torch.where(pad.unsqueeze(-1), noise, V0), pg["adj"], pg["active"], 5)
    assert torch.allclose(page["halt"], ref, atol=1e-6)


def test_closing_a_sender_changes_only_downstream(batch):
    T, pg = 6, batch["turns"][0]
    N = pg["active"].shape[1]
    m0 = _model()
    V0 = _v0(m0, pg)
    ref = torch.stack(m0._run_page(V0, pg["adj"], pg["active"], T)["V_steps"])
    seen = kept = 0
    for j in range(N):
        kids = pg["adj"][:, :, j] > 0                                # direct receivers of j
        if not kids.any():
            continue
        m = _override(_model(), lambda lg, j=j: {**lg, "send": lg["send"].index_fill(1, torch.tensor([j]), -1e4)})
        page = m._run_page(V0, pg["adj"], pg["active"], T)
        assert (page["send"][:, :, j] == 0).all()
        down = m.reach_targets(pg["adj"], kids.float(), N)[-1] > 0   # slots with a path from j
        diff = (torch.stack(page["V_steps"]) - ref).abs().amax(-1)   # [T, B, N]
        assert (diff[:, ~down] <= 1e-6).all()
        # j is the only sender: the receiver must change. With other senders max aggregation may hide j
        # (two identical sources send the same message), so nothing is required there.
        sole = kids & (pg["adj"].sum(2) == 1)
        assert (diff.amax(0)[sole] > 1e-4).all()
        seen += int(sole.sum())
        kept += int((~down & (pg["active"] > 0)).sum())
    assert seen > 10 and kept > 10


def test_write_logits_read_at_stopping_step(batch):
    m = _model()
    s = torch.tensor([2, 3, 4, 5, 6, 7])
    _, info = m(batch, ctl=Ctl(halt="fixed", fixed_steps=s))
    rows = torch.arange(6)
    for t, page in enumerate(info["pages"]):
        assert torch.equal(info["steps"][t], s)
        V = torch.stack(info["V_steps"][t])
        x = torch.cat([V[s - 1, rows], V[s - 1, rows] - V[s - 2, rows]], -1)
        assert torch.allclose(info["gate_logits"][t], m.heads["write"](x).squeeze(-1), atol=1e-6)
        assert not torch.allclose(info["gate_logits"][t][0], page["write"][-1, 0])   # row 0 stopped early


def _loss(m, b, send_cost):
    ctl = Ctl(sel="learned", halt="gold", jitter=3, tf_prob=0.5, rng=random.Random(0))
    logits, info = m(b, ctl=ctl)
    loss = m.answer_loss(logits, b)[0] + m.reach_loss(info, b) + m.halt_loss(info, b) + m.gate_loss(info, b)
    return loss + send_cost * m.send_open_fraction(info, b) if send_cost else loss


def test_training_step_gradients(batch):
    m = _model().train()
    loss = _loss(m, batch, 0.01)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    for k in DECISIONS:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads[k].parameters()), k
    before = {k: m.heads[k][0].weight.detach().clone() for k in DECISIONS}
    torch.optim.AdamW(m.parameters(), lr=1e-3).step()
    assert all(not torch.equal(before[k], m.heads[k][0].weight) for k in DECISIONS)


def test_send_learns_from_task_losses_and_not_when_open(batch):
    m = _model().train()
    _loss(m, batch, 0.0).backward()                                  # no send cost
    assert m.heads["send"][0].weight.grad.abs().sum() > 0
    m = _model(send_open=True).train()
    _loss(m, batch, 0.0).backward()
    assert all(p.grad is None for p in m.heads["send"].parameters())
    assert all(m.heads[k][0].weight.grad.abs().sum() > 0 for k in ("write", "halt"))


def test_tiny_eval_with_learned_halting(eps, batch):
    m = _model()
    with torch.no_grad():
        _, info = m(batch, ctl=Ctl(halt="learned"))
    for hl, s in zip(info["halt_logits"], info["steps"]):
        for b in range(hl.shape[1]):
            on = (hl[:, b] > 0).nonzero()
            assert int(s[b]) == (int(on[0]) + 1 if len(on) else hl.shape[0])
    n = sum(1 for e in eps for p in e["pages"] if p["question"])
    for cond in ("free", "budget"):
        r = tb.evaluate(m, eps, "W2", cond, bs=4)
        assert r["n"] == n and 0 <= r["send_open_fraction"] <= 1 and r["halt_bce"] == r["halt_bce"]
