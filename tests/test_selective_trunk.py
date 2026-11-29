"""Stage 7F, version "trunk": heads, page loop, losses, evaluation and checkpoint round trip."""
import random

import pytest
import torch

from scripts import train_budgeted as tb
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import collate_paged
from src.models.budgeted_model import Ctl
from src.models.selective_base import SEND_BIAS, WRITE_BIAS
from src.models.selective_trunk import SharedTrunk

D = 64


@pytest.fixture(scope="module")
def eps():
    return [e for e in pp.generate_split(150, "bmodel", 3, 3) if e["pages"][1]["question"] and e["pages"][2]["question"]][:6]


def _b(eps):
    return collate_paged(eps, key_gen=torch.Generator().manual_seed(0), mark_exits=True)


def _model(processor="liminal", **kw):
    return tb.build(processor, 0, version="trunk", **kw).eval()


def _v0(m, pg):
    return m.role(pg["role"]) * pg["active"].unsqueeze(-1)


def _x(Vs, V0, s, rows):
    """Score input [V_s, V_s - V_{s-1}] per row (s is 1-based)."""
    allV = torch.stack([V0] + list(Vs))
    return torch.cat([allV[s, rows], allV[s, rows] - allV[s - 1, rows]], -1)


# ---- heads -----------------------------------------------------------------------------
def test_shapes_params_and_bias_init(eps):
    m = _model()
    assert isinstance(m, SharedTrunk)
    lg = m.score_slots(torch.randn(3, 7, 2 * D))
    assert set(lg) == {"send", "write", "halt"} and all(v.shape == (3, 7) for v in lg.values())
    want = 2 * D * 48 + 48 + 3 * (48 + 1)
    assert want == 6339 and m.control_params() == want == m.param_groups()["control"]
    g = m.param_groups()
    assert g["total"] == sum(p.numel() for p in m.parameters()) == sum(v for k, v in g.items() if k != "total")
    assert [float(m.outputs[k].bias) for k in ("send", "write", "halt")] == [SEND_BIAS, WRITE_BIAS, 0.0]
    b = _b(eps)
    logits, info = m(b, ctl=Ctl(halt="fixed", fixed_steps=4))
    assert all(x.shape == (len(eps), 2) for x in logits)
    for pg, page, hl, gl in zip(b["turns"], info["pages"], info["halt_logits"], info["gate_logits"]):
        N = pg["active"].shape[1]
        assert page["send"].shape == page["write"].shape == (4, len(eps), N)
        assert hl.shape == (4, len(eps)) and gl.shape == (len(eps), N)
    assert 0.0 < float(m.send_open_fraction(info, b)) < 1.0
    m = _model(send_open=True)
    _, info = m(b, ctl=Ctl(halt="fixed", fixed_steps=4))
    assert float(m.send_open_fraction(info, b)) == 1.0


def test_each_output_reaches_trunk_and_only_its_own_layer():
    m = _model()
    x = torch.randn(4, 9, 2 * D)
    for k in ("send", "write", "halt"):
        m.zero_grad(set_to_none=True)
        m.score_slots(x)[k].sum().backward()
        assert m.trunk[0].weight.grad.abs().sum() > 0 and m.trunk[0].bias.grad.abs().sum() > 0
        for j in ("send", "write", "halt"):
            for p in m.outputs[j].parameters():
                if j == k:
                    assert p.grad.abs().sum() > 0
                else:
                    assert p.grad is None or (p.grad == 0).all()


# ---- page loop ---------------------------------------------------------------------------
@pytest.mark.parametrize("processor", ["liminal", "gin_soft", "hyb_raw_gru", "hyb_pair_ln"])
def test_send_open_equals_T_steps_at_once(eps, processor):
    m = _model(processor, send_open=True)
    for pg in _b(eps)["turns"]:
        V0 = _v0(m, pg)
        with torch.no_grad():
            page = m._run_page(V0, pg["adj"], pg["active"], 7)
            m.set_steps(7)
            ref = m.workspace(V0, E_0=pg["adj"].unsqueeze(-1), A_0=pg["active"])[1]["V_steps"]
        assert (page["send"] == 1).all() and len(ref) == 7
        assert torch.allclose(torch.stack(page["V_steps"]), torch.stack(ref), atol=1e-5)


def test_padded_slots_cannot_affect_halt(eps):
    m = _model()
    pg = next(p for p in _b(eps)["turns"] if (p["active"] == 0).any())
    adj, act, V0 = pg["adj"], pg["active"], _v0(m, pg)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        base = m._run_page(V0, adj, act, 5)["halt"]
        noisy = V0 + 10 * torch.randn(V0.shape, generator=gen) * (1 - act).unsqueeze(-1)
        assert torch.allclose(m._run_page(noisy, adj, act, 5)["halt"], base, atol=1e-5)
        B, N = act.shape                                        # three extra padded slots
        adj2, act2 = torch.zeros(B, N + 3, N + 3), torch.zeros(B, N + 3)
        adj2[:, :N, :N], act2[:, :N] = adj, act
        V2 = torch.cat([V0, 10 * torch.randn(B, 3, D, generator=gen)], 1)
        assert torch.allclose(m._run_page(V2, adj2, act2, 5)["halt"], base, atol=1e-5)

        orig = m.score_slots

        def bump(mask):
            def f(x):
                lg = orig(x)
                return {**lg, "halt": lg["halt"] + 100.0 * mask}
            return f
        m.score_slots = bump(1 - act)
        assert torch.allclose(m._run_page(V0, adj, act, 5)["halt"], base, atol=1e-5)
        slot0 = torch.zeros(B, N)                               # positive control: slot 0 is active
        slot0[:, 0] = 1
        assert (act[:, 0] == 1).all()
        m.score_slots = bump(slot0)
        assert (m._run_page(V0, adj, act, 5)["halt"] < base - 50).all()


def test_halt_is_minus_max_over_active_slots(eps):
    m = _model()
    b = _b(eps)
    pg = b["turns"][0]
    V0 = _v0(m, pg)
    rows = torch.arange(b["B"])
    with torch.no_grad():
        page = m._run_page(V0, pg["adj"], pg["active"], 4)
        for t in range(1, 5):
            h = m.score_slots(_x(page["V_steps"], V0, torch.full((b["B"],), t), rows))["halt"]
            want = torch.stack([-h[i][pg["active"][i] > 0].max() for i in range(b["B"])])
            assert torch.allclose(page["halt"][t - 1], want, atol=1e-6)


def test_send_gate_uses_previous_state_and_tau(eps):
    m = _model()
    m.tau = 0.3
    pg = _b(eps)["turns"][0]
    V0 = _v0(m, pg)
    rows = torch.arange(V0.shape[0])
    with torch.no_grad():
        page = m._run_page(V0, pg["adj"], pg["active"], 3)
        first = m.score_slots(torch.cat([V0, torch.zeros_like(V0)], -1))["send"]
        assert torch.allclose(page["send_soft"][0], torch.sigmoid(first / 0.3))
        for t in (1, 2):
            lg = m.score_slots(_x(page["V_steps"], V0, torch.full_like(rows, t), rows))["send"]
            assert torch.allclose(page["send_soft"][t], torch.sigmoid(lg / 0.3), atol=1e-6)


def test_write_logits_are_read_at_the_stopping_step(eps):
    m = _model()
    b = _b(eps)
    s = torch.arange(1, b["B"] + 1)
    rows = torch.arange(b["B"])
    with torch.no_grad():
        _, info = m(b, read=False, ctl=Ctl(halt="fixed", fixed_steps=s))
        for pg, page, gl, st in zip(b["turns"], info["pages"], info["gate_logits"], info["steps"]):
            assert torch.equal(st, s)
            want = m.score_slots(_x(page["V_steps"], _v0(m, pg), s, rows))["write"]
            assert torch.allclose(gl, want, atol=1e-6)
            assert not torch.allclose(gl[0], page["write"][-1, 0], atol=1e-4)     # row 0 stopped at step 1, not T


def test_closing_one_sender_changes_only_its_descendants(eps):
    m = _model()
    pg = _b(eps)["turns"][0]
    adj, act, V0 = pg["adj"], pg["active"], _v0(m, pg)
    B, N, _ = adj.shape
    T = 6
    with torch.no_grad():
        base = torch.stack(m._run_page(V0, adj, act, T)["V_steps"])
    orig = m.score_slots
    n_closed = 0
    for i in range(B):
        sole = (adj[i].sum(1) == 1).float()                     # receivers with exactly one sender
        j = int((adj[i] * sole.unsqueeze(1)).sum(0).argmax())   # the sender with most such receivers
        direct = (adj[i][:, j] > 0) & (sole > 0)
        if not direct.any():
            continue
        n_closed += 1
        desc = adj[i][:, j] > 0
        for _ in range(N):
            desc = desc | ((adj[i] > 0) & desc.unsqueeze(0)).any(1)

        def closed(x, i=i, j=j):
            lg = orig(x)
            send = lg["send"].clone()
            send[i, j] = -1e9
            return {**lg, "send": send}
        m.score_slots = closed
        with torch.no_grad():
            page = m._run_page(V0, adj, act, T)
        assert (page["send"][:, i, j] == 0).all()
        diff = (torch.stack(page["V_steps"]) - base).abs().amax((0, 3))           # [B, N]
        assert (~desc & (act[i] > 0)).any()
        assert (diff[i][direct] > 1e-3).all()                   # they lost their only message
        assert (diff[i][~desc] < 1e-5).all()                    # no path from j
        assert (diff[[k for k in range(B) if k != i]] < 1e-5).all()               # other rows
    assert n_closed > 0


# ---- training and evaluation -----------------------------------------------------------
def test_training_step_gradients(eps):
    m = tb.build("liminal", 0, version="trunk")
    b = _b(eps)
    logits, info = m(b, ctl=Ctl(sel="learned", halt="gold", jitter=3, tf_prob=0.5, rng=random.Random(1)))
    loss = (m.answer_loss(logits, b)[0] + m.reach_loss(info, b) + m.halt_loss(info, b) + m.gate_loss(info, b)
            + 0.01 * m.send_open_fraction(info, b))
    assert torch.isfinite(loss)
    loss.backward()
    for mod in (m.trunk, *m.outputs.values()):
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    before = {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("trunk", "outputs"))}
    torch.optim.AdamW(m.parameters(), lr=1e-3).step()
    assert len(before) == 8 and all(not torch.equal(v, m.state_dict()[k]) for k, v in before.items())


def test_send_learns_from_answer_and_reach_without_the_cost(eps):
    m = tb.build("liminal", 0, version="trunk")
    b = _b(eps)
    for name in ("answer", "reach"):
        m.zero_grad(set_to_none=True)
        logits, info = m(b, ctl=Ctl(halt="gold"))
        (m.answer_loss(logits, b)[0] if name == "answer" else m.reach_loss(info, b)).backward()
        assert m.outputs["send"].weight.grad.abs().sum() > 0


def test_eval_learned_halting_and_checkpoint_round_trip(tmp_path, eps):
    args = tb.parse_args(["--run-name", "x", "--version", "trunk", "--sup", "W2"])
    m = _model()
    m.tau = 0.5
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():                       # weights must differ from a fresh seed-0 build
        for p in m.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=gen))
    for cond in ("free", "budget"):
        r = tb.evaluate(m, eps, "W2", cond, bs=4)
        assert r["n"] == sum(1 for e in eps for p in e["pages"] if p["question"])
        assert 0.0 < r["send_open_fraction"] <= 1.0 + 1e-6 and r["steps_used_mean"] >= 3
    tb.save(tmp_path / "m.pt", m, {"args": vars(args), "tau": m.tau})
    m2, meta = tb.load_budgeted_model(tmp_path / "m.pt")
    assert isinstance(m2, SharedTrunk) and m2.tau == 0.5 and meta["args"]["version"] == "trunk"
    assert all(torch.equal(v, m2.state_dict()[k]) for k, v in m.state_dict().items())
    b = _b(eps)
    with torch.no_grad():
        l1, i1 = m(b, ctl=Ctl(halt="learned"))
        l2, i2 = m2(b, ctl=Ctl(halt="learned"))
    assert all(torch.equal(x, y) for x, y in zip(l1, l2))
    assert all(torch.equal(x, y) for x, y in zip(i1["steps"], i2["steps"]))
