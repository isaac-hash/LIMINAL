"""Stage 7C: page-store collation and the fetch model."""
import pytest
import torch

from scripts import train_fetch as tf
from src.data import prosqa_paged as pp
from src.data.prosqa_fetch import chain_pages, collate_fetch, eligible, query_page
from src.models.budgeted_model import Ctl
from src.models.fetch_model import FetchCtl


@pytest.fixture(scope="module")
def eps():
    return eligible(pp.generate_split(120, "fetch", 4, 4))[:6]


def test_collate_fetch_shapes_and_labels(eps):
    b = collate_fetch(eps, key_gen=torch.Generator().manual_seed(0))
    B, K = len(eps), 4
    assert b["adj"].shape[:2] == (B, K) and b["src_key"].shape == (B, K, 3, 16)
    for i, e in enumerate(eps):
        qp = int(b["qpage"][i])
        assert qp == query_page(e) and e["pages"][qp]["question"]["span"] >= 1
        assert (b["role"][i, qp] == 2).sum() == 2
        assert all(int((b["role"][i, j] == 2).sum()) == 0 for j in range(K) if j != qp)
        ch = chain_pages(e, qp)
        assert set(ch) == {j for j in range(K) if b["chain"][i, j]} and 0 in ch and qp in ch
        assert len(ch) == e["pages"][qp]["question"]["span"] + 1                  # one page per portal on the chain
        assert b["reach_page"][i, 0] and b["reach_page"][i, qp]
        assert int(b["chain_len"][i]) == len(ch) <= int(b["n_reach_pages"][i])


def test_forward_modes_and_budget(eps):
    m = tf.build("liminal", 0).eval()
    b = collate_fetch(eps, key_gen=torch.Generator().manual_seed(0))
    for order in ("learned", "random", "oracle"):
        gen = torch.Generator().manual_seed(1)
        ans, info = m(b, Ctl(halt="learned"), FetchCtl(order=order, stop="gold", gen=gen))
        assert ans.shape == (len(eps), 2) and (info["n_fetch"] >= 1).all()
    ans, info = m(b, Ctl(halt="gold"), FetchCtl(order="oracle", stop="gold", gen=torch.Generator().manual_seed(1)))
    # oracle order with gold stop fetches only chain pages, in a feasible order, when records exist (gold selection)
    assert info["n_fetch"].max() <= b["K"]
    bud = torch.full((len(eps),), 2.0)
    _, info = m(b, Ctl(halt="fixed", fixed_steps=3), FetchCtl(order="random", stop="learned", budget=bud,
                                                              gen=torch.Generator().manual_seed(2)))
    assert (info["n_fetch"] <= 2).all()


def test_losses_and_training_step(eps):
    m = tf.build("liminal", 0)
    b = collate_fetch(eps, key_gen=torch.Generator().manual_seed(0))
    import random
    r = random.Random(0)
    ans, info = m(b, Ctl(halt="gold", jitter=2, tf_prob=1.0, rng=r), FetchCtl(stop="gold", tf_prob=1.0, rng=r))
    L = m.losses(info, b)
    assert all(torch.isfinite(v) for v in L.values())
    (L["ce"] + L["reach"] + L["halt"] + L["gate"] + L["stop"] + L["fetch"]).backward()
    for mod in (m.fetch_head, m.stop_head, m.gate_head, m.halt_head, m.write_proj):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    # with gold writes and chain fetches the options' page is reached on (almost) every row
    assert info["ans_valid"].float().mean() > 0.8


def test_evaluate_and_smoke_training(tmp_path, eps):
    m = tf.build("liminal", 0)
    for budget in ("generous", "tight", "none"):
        r = tf.evaluate(m, eps, budget, bs=4)
        assert r["n"] == len(eps) and 0 <= r["accuracy"] <= 1
    out = tmp_path / "runs"
    rc = tf.main(["--run-name", "smoke", "--n-train", "40", "--n-valid", "20", "--epochs", "1", "--batch-size", "8",
                  "--out-root", str(out)])
    assert rc == 0
    m2, meta = tf.load_fetch_model(next(out.iterdir()) / "best.pt")
    assert meta["args"]["cap"] == 4
