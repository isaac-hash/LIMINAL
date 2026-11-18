"""Stage 7A: key-addressed store and the paged model."""
import copy
import random

import pytest
import torch

from scripts.train_paged import build, evaluate, load_paged_model, save
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import KEY_DIM, collate_paged
from src.models.keyed_store import KeyedStore
from src.models.message_passing import MessagePassingLayer


def _keys(n, seed=0):
    return torch.nn.functional.normalize(torch.randn(n, KEY_DIM, generator=torch.Generator().manual_seed(seed)), dim=-1)


def _batch(eps, seed=0, **kw):
    return collate_paged(eps, key_gen=torch.Generator().manual_seed(seed), **kw)


@pytest.fixture(scope="module")
def eps():
    return [e for e in pp.generate_split(120, "model", 3, 3) if e["pages"][1]["question"] and e["pages"][2]["question"]][:6]


@pytest.fixture(scope="module")
def model():
    m = build("liminal", 0)
    m.set_steps(6)
    return m.eval()


# ---- store -----------------------------------------------------------------------------
def test_store_read_write_update():
    k = _keys(6)
    s = KeyedStore.empty(2, KEY_DIM, 4)
    pay, hit = s.read(k[:3].expand(2, 3, -1), torch.ones(2, 3))
    assert not hit.any() and pay.abs().sum() == 0
    p1 = torch.arange(24.0).view(2, 3, 4)
    s = s.write(k[:3].expand(2, 3, -1), p1, torch.tensor([[1, 1, 0], [1, 1, 1]]), turn=0)
    assert s.count().tolist() == [2, 3]
    q = torch.stack([k[[2, 1, 5]], k[[0, 4, 2]]])                 # mixed order, some absent
    pay, hit = s.read(q, torch.ones(2, 3))
    assert hit.tolist() == [[False, True, False], [True, False, True]]
    assert torch.equal(pay[0, 1], p1[0, 1]) and torch.equal(pay[1, 0], p1[1, 0]) and torch.equal(pay[1, 2], p1[1, 2])
    assert pay[0, 0].abs().sum() == 0
    # second write: entity 1 updates its record, entity 3 is new; padding slots are ignored
    p2 = -torch.ones(2, 3, 4)
    s2 = s.write(torch.stack([k[[1, 3, 0]], k[[1, 3, 0]]]), p2, torch.tensor([[1, 1, 0], [1, 1, 0]]), turn=1)
    assert s2.count().tolist() == [3, 4]
    pay, hit = s2.read(k[:4].expand(2, 4, -1), torch.ones(2, 4))
    assert torch.equal(pay[0, 1], p2[0, 0]) and torch.equal(pay[0, 0], p1[0, 0]) and torch.equal(pay[0, 3], p2[0, 1])
    assert not hit[0, 2] and hit[1, 2]
    _, hit = s2.read(k[:4].expand(2, 4, -1), torch.tensor([[1, 0, 1, 1], [1, 1, 1, 1.0]]))
    assert not hit[0, 1]


def test_store_test_helpers():
    k = _keys(5)
    s = KeyedStore.empty(2, KEY_DIM, 3).write(k[:4].expand(2, 4, -1), torch.randn(2, 4, 3), torch.ones(2, 4), 0)
    q, act = k.expand(2, 5, -1), torch.ones(2, 5)
    pay, hit = s.read(q, act)
    pay_s, hit_s = s.shuffled(torch.Generator().manual_seed(1)).read(q, act)
    assert torch.equal(pay, pay_s) and torch.equal(hit, hit_s)
    assert not s.emptied().read(q, act)[1].any()
    pay_o, hit_o = s.payload_from_other_episode().read(q, act)
    assert torch.equal(hit, hit_o) and not torch.allclose(pay, pay_o)
    assert torch.equal(s.other_episode().payload[0], s.payload[1])
    sw = s.swap_keys(k[0].expand(2, -1), k[4].expand(2, -1), torch.tensor([True, False]))   # key 4 has no record
    pay_w, hit_w = sw.read(q, act)
    assert hit_w[0].tolist() == [False, True, True, True, True] and torch.equal(pay_w[0, 4], pay[0, 0])
    assert torch.equal(pay_w[1], pay[1])
    sw = s.swap_keys(k[0].expand(2, -1), k[1].expand(2, -1), torch.tensor([True, True]))
    pay_w, _ = sw.read(q, act)
    assert torch.equal(pay_w[:, 0], pay[:, 1]) and torch.equal(pay_w[:, 1], pay[:, 0])


# ---- model -----------------------------------------------------------------------------
def test_shapes_and_store_growth(model, eps):
    b = _batch(eps)
    logits, info = model(b)
    assert len(logits) == 3 and all(l.shape == (len(eps), 2) for l in logits)
    assert info["store"].count().tolist() == [e["n_entities"] for e in eps]      # every entity has one record
    assert not info["hits"][0].any()
    for t in (1, 2):                                   # only entities seen before have a record: the region sources
        for i, e in enumerate(eps):
            earlier = {v for pg in e["pages"][:t] for v in pg["entities"]}
            want = [v in earlier for v in e["pages"][t]["entities"]]
            assert info["hits"][t][i, :len(want)].tolist() == want


def test_slot_order_invariance(model, eps):
    b = _batch(eps)
    shuf = copy.deepcopy(eps)
    rng = random.Random(0)
    for e in shuf:
        for pg in e["pages"]:
            rng.shuffle(pg["entities"])
    l1, _ = model(b)
    l2, _ = model(_batch(shuf))
    for a, c in zip(l1, l2):
        assert torch.allclose(a, c, atol=1e-5)


def test_store_changes_later_pages_only(model, eps):
    b = _batch(eps)
    base, _ = model(b)
    for kw in ({"read": False}, {"write": False}, {"hook": lambda t, s, pg: s.emptied()}):
        out, _ = model(b, **kw)
        assert torch.equal(out[0], base[0])
        assert not torch.allclose(out[1], base[1])
    off = build("liminal", 0, use_store=False)
    off.load_state_dict(model.state_dict())
    off.set_steps(6)
    out, _ = off.eval()(b)
    nr, _ = model(b, read=False)
    assert all(torch.equal(a, c) for a, c in zip(out, nr))
    gen = torch.Generator().manual_seed(3)
    out, _ = model(b, hook=lambda t, s, pg: s.shuffled(gen))
    assert all(torch.allclose(a, c, atol=1e-6) for a, c in zip(out, base))


def test_gradient_reaches_the_writer_through_the_store(eps):
    m = build("liminal", 0)
    m.set_steps(4)
    b = _batch(eps)
    logits, _ = m(b)
    logits[2].sum().backward()
    assert m.write_proj[0].weight.grad.abs().sum() > 0 and m.read_inj[0].weight.grad.abs().sum() > 0
    m.zero_grad()
    logits, _ = m(b, detach_store=True)
    logits[2].sum().backward()
    assert m.write_proj[0].weight.grad is None or m.write_proj[0].weight.grad.abs().sum() == 0
    assert m.read_inj[0].weight.grad.abs().sum() > 0


def test_sparse_messages_equal_dense(model, eps):
    b = _batch(eps)
    base, _ = model(b)
    layers = [x for x in model.workspace.modules() if isinstance(x, MessagePassingLayer)]
    assert layers and all(x.sparse_messages for x in layers)
    try:
        for x in layers:
            x.sparse_messages = False
        dense, _ = model(b)
    finally:
        for x in layers:
            x.sparse_messages = True
    assert all(torch.allclose(a, c, atol=1e-5) for a, c in zip(base, dense))


def test_losses_and_reach_targets(model, eps):
    b = _batch(eps)
    logits, info = model(b)
    ce, correct, n = model.answer_loss(logits, b)
    assert int(n) == sum(1 for e in eps for pg in e["pages"] if pg["question"]) and torch.isfinite(ce)
    assert torch.isfinite(model.reach_loss(info, b))
    for i, e in enumerate(eps):                       # targets at T >= H equal reachability from the root
        adj: dict = {}
        for pg in e["pages"]:
            for s, d in pg["edges"]:
                adj.setdefault(s, []).append(d)
        reach = set(pp._bfs(adj, [e["root"]]))
        for t, pg in enumerate(e["pages"]):
            tt = b["turns"][t]
            r = model.reach_targets(tt["adj"], tt["r0"], 9)[-1][i]
            assert [bool(x) for x in r[:len(pg["entities"])]] == [v in reach for v in pg["entities"]]


def test_evaluate_gin_and_reload(tmp_path, eps):
    m = build("gin_soft", 1)
    r = evaluate(m, eps, 4, bs=4)
    assert r["n"] == sum(1 for e in eps for pg in e["pages"] if pg["question"]) and 0 <= r["accuracy"] <= 1
    assert r["span0"]["n"] == len(eps) and "reach_nll" in r
    args = {"processor": "gin_soft", "seed": 1, "no_store": False, "record_dim": 16}
    save(tmp_path / "m.pt", m, {"args": args, "epoch": 0})
    m2, meta = load_paged_model(tmp_path / "m.pt")
    assert meta["epoch"] == 0 and evaluate(m2, eps, 4, bs=4)["predictions"] == r["predictions"]
