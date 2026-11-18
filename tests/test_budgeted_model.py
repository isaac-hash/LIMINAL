"""Stage 7B: capped store, exit cue and labels, budgeted model (selection, halting, budgets)."""
import json

import pytest
import torch

from scripts import train_budgeted as tb
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import KEY_DIM, collate_paged
from src.models.budgeted_model import BudgetedReasoner, Ctl
from src.models.keyed_store import KeyedStore


def _keys(n, seed=0):
    return torch.nn.functional.normalize(torch.randn(n, KEY_DIM, generator=torch.Generator().manual_seed(seed)), dim=-1)


@pytest.fixture(scope="module")
def eps():
    return [e for e in pp.generate_split(150, "bmodel", 3, 3) if e["pages"][1]["question"] and e["pages"][2]["question"]][:6]


def _b(eps, **kw):
    return collate_paged(eps, key_gen=torch.Generator().manual_seed(0), mark_exits=True, **kw)


# ---- capped store ----------------------------------------------------------------------
def test_capped_store_evicts_least_recent_then_lowest_score():
    k = _keys(8)
    s = KeyedStore.empty(1, KEY_DIM, 2)
    for t, ids in enumerate([[0, 1], [2, 3]]):
        s = s.write(k[ids].unsqueeze(0), torch.full((1, 2, 2), float(t)), torch.ones(1, 2), t, cap=3,
                    score=torch.tensor([[0.0, 5.0]]))
    assert s.count().item() == 3 and s.size == 3
    pay, hit = s.read(k[:4].unsqueeze(0), torch.ones(1, 4))
    assert hit[0].tolist() == [False, True, True, True]          # turn-0 record with the lower score is gone
    s = s.write(k[[1]].unsqueeze(0), torch.full((1, 1, 2), 9.0), torch.ones(1, 1), 2, cap=3)    # update in place
    pay, hit = s.read(k[:4].unsqueeze(0), torch.ones(1, 4))
    assert hit[0].tolist() == [False, True, True, True] and pay[0, 1, 0] == 9.0
    s = s.write(k[[5]].unsqueeze(0), torch.zeros(1, 1, 2), torch.ones(1, 1), 3, cap=3)
    _, hit = s.read(k[:6].unsqueeze(0), torch.ones(1, 6))
    assert hit[0, 5] and int(hit.sum()) == 3                       # the oldest write (key 2 or 3, turn 1) leaves


def test_capped_store_gradient_survives():
    k = _keys(3)
    p = torch.randn(1, 3, 2, requires_grad=True)
    s = KeyedStore.empty(1, KEY_DIM, 2).write(k.unsqueeze(0), p, torch.ones(1, 3), 0, cap=2, score=torch.zeros(1, 3))
    s.payload.sum().backward()
    assert p.grad.abs().sum() > 0 and s.size == 2


# ---- labels and cues -----------------------------------------------------------------
def test_exit_cue_and_gold_labels(eps):
    b = _b(eps)
    adj_all = [pp._adj([x for pg in e["pages"] for x in pg["edges"]]) for e in eps]
    for i, e in enumerate(eps):
        reach = set(pp._bfs(adj_all[i], [e["root"]]))
        for t, pg in enumerate(e["pages"]):
            tt = b["turns"][t]
            pos = {v: j for j, v in enumerate(pg["entities"])}
            ex = {v for g in pg["regions"] for v in g["exits"]}
            assert {v for v in pg["entities"] if tt["exit"][i, pos[v]] > 0} == ex
            assert {v for v in pg["entities"] if tt["role"][i, pos[v]] == 3} == ex
            assert {v for v in pg["entities"] if tt["need"][i, pos[v]] > 0} == {v for v in ex if v in reach}
            assert tt["t_star"][i] >= 1
    plain = collate_paged(eps, key_gen=torch.Generator().manual_seed(0))
    assert all((tt["role"] != 3).all() for tt in plain["turns"])


def test_exit_cue_does_not_reveal_reachability():
    big = pp.generate_split(600, "cue", 3, 4)
    n_ex = n_reached = 0
    n_q = n_cue_pred = 0
    for e in big:
        reach = set(pp._bfs(pp._adj([x for pg in e["pages"] for x in pg["edges"]]), [e["root"]]))
        for pg in e["pages"]:
            for g in pg["regions"]:
                for v in g["exits"]:
                    n_ex += 1
                    n_reached += v in reach
            q = pg["question"]
            if q:   # "an option's region has more exits" as a rule for the target
                ex = {g["source"]: len(g["exits"]) for g in pg["regions"]}
                t_ex, n_ex_ = ex[q["pivot"]], ex[q["neg_source"]]
                if t_ex != n_ex_:
                    n_q += 1
                    n_cue_pred += t_ex > n_ex_
    assert n_q > 100 and abs(n_cue_pred / n_q - 0.5) < 3.5 * 0.5 / n_q ** 0.5
    assert 0.2 < n_reached / n_ex < 0.8


def test_t_star_is_the_reach_fixed_point(eps):
    from src.models.paged_model import PagedReasoner
    b = _b(eps)
    for tt in b["turns"]:
        r = PagedReasoner.reach_targets(tt["adj"], tt["r0"], 30)
        for i in range(len(eps)):
            ts = int(tt["t_star"][i])
            assert torch.equal(r[ts - 1, i], r[-1, i])
            if ts > 1:
                assert not torch.equal(r[ts - 2, i], r[-1, i])


# ---- model -----------------------------------------------------------------------------
def _model(**kw):
    m = tb.build(kw.pop("processor", "liminal"), 0, **kw)
    return m.eval()


def test_shapes_budget_and_steps(eps):
    m = _model()
    b = _b(eps)
    logits, info = m(b, ctl=Ctl(halt="gold"))
    assert len(logits) == 3 and all(l.shape == (len(eps), 2) for l in logits)
    assert torch.equal(info["steps_used"], sum(pg["t_star"] for pg in b["turns"]).float())
    assert info["store"].size <= m.cap and info["store_sizes"][-1].max() <= m.cap
    bud = torch.full((len(eps),), 4.0)
    _, info = m(b, ctl=Ctl(halt="learned", budget=bud))
    assert (info["steps_used"] >= 3).all() and (info["steps_used"] <= 4 + 2).all()   # >= 1 step per page; budget + floor
    _, info = m(b, ctl=Ctl(halt="fixed", fixed_steps=5))
    assert (info["steps_used"] == 15).all()


def test_selection_modes(eps):
    m = _model()
    b = _b(eps)
    _, base = m(b, ctl=Ctl(sel="learned", halt="fixed", fixed_steps=4))
    assert all(int(s.sum(1).max()) <= m.cap for s in base["sel"])
    _, gold = m(b, ctl=Ctl(sel="gold", halt="fixed", fixed_steps=4))
    assert all(torch.equal(s, g) for s, g in zip(gold["sel"], gold["sel_gold"]))
    _, rnd = m(b, ctl=Ctl(sel="random", halt="fixed", fixed_steps=4, gen=torch.Generator().manual_seed(1)))
    assert all(torch.equal(a.sum(1), c.sum(1)) for a, c in zip(rnd["sel"], base["sel"]))


def test_gate_and_halt_losses_train_their_heads(eps):
    m = tb.build("liminal", 0)
    b = _b(eps)
    logits, info = m(b, ctl=Ctl(halt="gold"))
    loss = m.gate_loss(info, b) + m.halt_loss(info, b)
    loss.backward()
    assert m.gate_head[0].weight.grad.abs().sum() > 0 and m.halt_head[0].weight.grad.abs().sum() > 0
    m.zero_grad()
    ce, _, _ = m.answer_loss(logits, b)
    logits, info = m(b, ctl=Ctl(sel="gold", halt="fixed", fixed_steps=3))      # writes the reached exits: reads happen
    assert sum(int(h.sum()) for h in info["hits"]) > 0
    m.answer_loss(logits, b)[0].backward()
    assert m.gate_head[0].weight.grad.abs().sum() > 0 and m.write_proj[0].weight.grad.abs().sum() > 0


def test_persist_carries_previous_page_only(eps):
    m = _model(persist=True)
    b = _b(eps)
    logits, info = m(b, ctl=Ctl(halt="fixed", fixed_steps=5))
    assert not info["hits"][0].any()
    for t in (1, 2):
        for i, e in enumerate(eps):
            prev = set(e["pages"][t - 1]["entities"])
            want = [v in prev for v in e["pages"][t]["entities"]]
            assert info["hits"][t][i, :len(want)].tolist() == want


def test_gin_processor_runs(eps):
    m = _model(processor="gin_soft")
    logits, info = m(_b(eps), ctl=Ctl(halt="learned"))
    assert len(logits) == 3 and torch.isfinite(m.halt_loss(info, _b(eps)))


def test_evaluate_conditions_and_smoke_training(tmp_path, eps):
    m = _model()
    for sup in ("W0", "W2"):
        for cond in ("free", "budget", "budget_fixed", "gold_halt"):
            r = tb.evaluate(m, eps, sup, cond, bs=4)
            assert r["n"] == sum(1 for e in eps for p in e["pages"] if p["question"])
    out = tmp_path / "runs"
    rc = tb.main(["--run-name", "smoke", "--sup", "W2", "--n-train", "24", "--n-valid", "12", "--epochs", "1",
                  "--batch-size", "8", "--out-root", str(out)])
    assert rc == 0
    run = next(out.iterdir())
    m2, meta = tb.load_budgeted_model(run / "best.pt")
    assert meta["args"]["sup"] == "W2"
    assert json.loads((run / "summary.json").read_text())["best_epoch"] == 0
