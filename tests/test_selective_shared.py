"""Stage 7F version "shared": one score, three (scale, threshold) pairs."""
import random

import pytest
import torch

from scripts import train_budgeted as tb
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import collate_paged
from src.models.budgeted_model import Ctl
from src.models.selective_base import DECISIONS, SEND_BIAS, WRITE_BIAS
from src.models.selective_shared import SharedSignal


@pytest.fixture(scope="module")
def eps():
    return [e for e in pp.generate_split(150, "bmodel", 3, 3) if e["pages"][1]["question"] and e["pages"][2]["question"]][:6]


def _b(eps):
    return collate_paged(eps, key_gen=torch.Generator().manual_seed(0), mark_exits=True)


def _model(**kw):
    return tb.build(kw.pop("processor", "liminal"), 0, version="shared", **kw).eval()


def _set(m, a=None, b=None):
    with torch.no_grad():
        for k, v in (a or {}).items():
            m.a[k].fill_(v)
        for k, v in (b or {}).items():
            m.b[k].fill_(v)


def _v0(active, seed=1):
    return torch.randn(*active.shape, 64, generator=torch.Generator().manual_seed(seed)) * active.unsqueeze(-1)


# ---- head ------------------------------------------------------------------------------
def test_shapes_init_and_param_count():
    m = _model()
    assert isinstance(m, SharedSignal)
    x = torch.randn(3, 7, 128)
    lg = m.score_slots(x)
    assert set(lg) == set(DECISIONS) and all(v.shape == (3, 7) for v in lg.values())
    u = m.score(x).squeeze(-1)
    for k, b in (("send", SEND_BIAS), ("write", WRITE_BIAS), ("halt", 0.0)):
        assert torch.allclose(lg[k], u + b, atol=1e-5)                # softplus(a) = 1 at init
    want = (128 * 48 + 48) + (48 + 1) + 6
    assert want == 6247 and m.control_params() == want == m.param_groups()["control"]
    assert not hasattr(m, "gate_head") and not hasattr(m, "halt_head")


def test_monotone_in_one_score_for_any_scale():
    m = _model()
    # double: float32 rounding must not create ties or swaps between near-equal scores
    m = m.double()
    x = torch.randn(5, 40, 128, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    u = m.score(x).squeeze(-1)
    for a in ({"send": -2.0, "write": 1.5, "halt": 0.0}, {"send": 3.0, "write": -1.0, "halt": -3.0}):
        _set(m, a=a, b={"send": -1.0, "write": 4.0, "halt": 0.3})
        lg = m.score_slots(x)
        for k in DECISIONS:
            assert (lg[k].gather(1, u.argsort(1)).diff(dim=1) > 0).all()
            assert torch.equal(lg[k].argsort(1), u.argsort(1))        # same slot ranking for every decision


# ---- page loop -----------------------------------------------------------------------
@pytest.mark.parametrize("processor", ["liminal", "gin_soft"])
def test_send_open_equals_plain_workspace(eps, processor):
    m = _model(processor=processor, send_open=True)
    pg = _b(eps)["turns"][0]
    n = int(pg["active"].sum(1).min())                                 # full page: every slot active
    cut = (pg["adj"][:, :n, :n], pg["active"][:, :n])
    assert (cut[1] == 1).all()
    T = 7
    for adj, act in (cut, (pg["adj"], pg["active"])):                  # full and padded
        V0 = _v0(act)
        page = m._run_page(V0, adj, act, T)
        m.set_steps(T)
        _, info = m.workspace(V0, E_0=adj.unsqueeze(-1), A_0=act)
        assert len(page["V_steps"]) == len(info["V_steps"]) == T
        for x, y in zip(page["V_steps"], info["V_steps"]):
            assert torch.allclose(x, y, atol=1e-5)
        assert (page["send"] == 1).all()
        assert page["halt"].shape == (T, act.shape[0])
        assert page["write"].shape == page["send"].shape == (T, *act.shape)


def test_closing_a_sender_affects_only_its_receivers(eps):
    m = _model()
    pg = _b(eps)["turns"][0]
    V0 = _v0(pg["active"])
    j = int(pg["adj"][0].sum(0).argmax())                              # a sender with receivers
    v_open = m._run_page(V0, pg["adj"], pg["active"], 1)["V_steps"][0]
    orig = m.score_slots

    def closed(x):
        lg = orig(x)
        send = lg["send"].clone()
        send[0, j] = -60.0
        return {**lg, "send": send}
    m.score_slots = closed
    v_closed = m._run_page(V0, pg["adj"], pg["active"], 1)["V_steps"][0]
    changed = (v_open - v_closed).abs().amax(-1) > 1e-6
    assert changed[0].any() and not changed[1:].any()
    assert (pg["adj"][0, changed[0], j] > 0).all()


def test_padded_slots_cannot_affect_halt_or_write(eps):
    m = _model()
    pg = _b(eps)["turns"][0]
    act, pad = pg["active"], pg["active"] <= 0
    assert pad.any()
    V0 = _v0(act)
    base = m._run_page(V0, pg["adj"], act, 5)
    noisy = m._run_page(V0 + 50.0 * torch.ones_like(V0) * pad.unsqueeze(-1), pg["adj"], act, 5)
    assert torch.allclose(base["halt"], noisy["halt"], atol=1e-5)
    orig = m.score_slots
    m.score_slots = lambda x: {k: v.masked_fill(pad, 1e4) for k, v in orig(x).items()}
    loud = m._run_page(V0, pg["adj"], act, 5)
    assert torch.equal(base["halt"], loud["halt"])
    sel = m._select(loud["write"][-1], pg, Ctl(), m.cap)
    assert sel.any() and not (sel & pad).any()


def test_write_logits_are_read_at_the_stopping_step(eps):
    m = _model()
    steps = torch.arange(1, len(eps) + 1)                              # a different stop for every row
    _, info = m(_b(eps), ctl=Ctl(halt="fixed", fixed_steps=steps))
    for page, g, Vs, s in zip(info["pages"], info["gate_logits"], info["V_steps"], info["steps"]):
        assert torch.equal(s, steps)
        for i in range(len(eps)):
            t = int(s[i]) - 1
            assert torch.equal(g[i], page["write"][t, i])
            if t > 0:
                x = torch.cat([Vs[t][i], Vs[t][i] - Vs[t - 1][i]], -1)
                assert torch.allclose(g[i], m.score_slots(x)["write"], atol=1e-5)
                assert not torch.allclose(g[i], page["write"][t - 1, i], atol=1e-5)


def test_ordered_thresholds_allow_stop_and_write(eps):
    m = _model()
    b = _b(eps)
    with torch.no_grad():
        m.score[2].weight.zero_()
        m.score[2].bias.fill_(0.5)                                     # every u = 0.5
    _set(m, b={"write": 0.0, "halt": -2.0})                            # write threshold 0 < u < halt threshold 2
    _, info = m(b, ctl=Ctl(halt="learned"))
    for page, g, s, sel, pg in zip(info["pages"], info["gate_logits"], info["steps"], info["sel"], b["turns"]):
        act = pg["active"] > 0
        assert (page["halt"][0] > 0).all() and (s == 1).all()          # no slot asks to go on: stops
        assert (g[act] > 0).all() and (sel.sum(1) > 0).all()           # and still writes
    # with one common threshold the two exclude each other
    _set(m, b={"write": -2.0, "halt": -2.0})
    _, info = m(b, ctl=Ctl(halt="learned"))
    assert all((s == 1).all() and not sel.any() for s, sel in zip(info["steps"], info["sel"]))
    _set(m, b={"write": 0.0, "halt": 0.0})
    _, info = m(b, ctl=Ctl(halt="learned"))
    assert all((s == 24).all() and sel.any() for s, sel in zip(info["steps"], info["sel"]))


# ---- training and evaluation ---------------------------------------------------------
def _losses(m, b):
    logits, info = m(b, ctl=Ctl(sel="learned", halt="gold", jitter=3, tf_prob=0.5, rng=random.Random(0)))
    return {"ce": m.answer_loss(logits, b)[0], "reach": m.reach_loss(info, b), "halt": m.halt_loss(info, b),
            "gate": m.gate_loss(info, b), "send": 0.01 * m.send_open_fraction(info, b)}


@pytest.mark.parametrize("processor", ["liminal", "gin_soft"])
@pytest.mark.parametrize("tau", [1.0, 0.3])                            # first and last training temperature
def test_training_step_gradients(eps, processor, tau):
    m = tb.build(processor, 0, version="shared")
    m.train()
    m.tau = tau
    loss = sum(_losses(m, _b(eps)).values())
    loss.backward()
    assert torch.isfinite(loss)
    grads = {n: p.grad for n, p in m.named_parameters() if n.startswith(("score.", "a.", "b."))}
    assert len(grads) == 4 + 6
    for n, g in grads.items():
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, n
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    before = {n: p.detach().clone() for n, p in m.named_parameters() if n in grads}
    torch.optim.AdamW(m.parameters(), lr=1e-3).step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert all(not torch.equal(p, before[n]) for n, p in m.named_parameters() if n in grads)


def test_each_loss_reaches_its_decision_scalars(eps):
    m = tb.build("liminal", 0, version="shared")
    b = _b(eps)
    # send has no label: it learns from reach, answer and the open fraction
    for loss, k in (("halt", "halt"), ("gate", "write"), ("send", "send"), ("reach", "send"), ("ce", "send")):
        m.zero_grad()
        _losses(m, b)[loss].backward()
        assert float(m.a[k].grad.abs()) > 0 and float(m.b[k].grad.abs()) > 0, (loss, k)


def test_small_eval_with_learned_halting(eps):
    for kw in ({}, {"send_open": True}, {"processor": "gin_soft"}):
        m = _model(**kw)
        for cond in ("free", "budget"):
            r = tb.evaluate(m, eps, "W2", cond, bs=4)
            assert r["n"] == sum(1 for e in eps for p in e["pages"] if p["question"])
            assert all(torch.isfinite(torch.tensor(r[k])) for k in ("nll", "reach_nll", "halt_bce"))
            if kw.get("send_open"):
                assert r["send_open_fraction"] == 1.0
            else:
                assert 0 < r["send_open_fraction"] <= 1 + 1e-6   # hard gate starts fully open
