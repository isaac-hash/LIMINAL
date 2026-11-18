"""Stage 7D: fact-stream data, merged episodes (U) and the memory baselines."""
import pytest
import torch

from scripts import train_budgeted as tb
from scripts import train_stream as ts
from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import collate_paged
from src.data.prosqa_stream import collate_stream, make_samples, merge_per_question
from src.models import memory_baselines as mb


@pytest.fixture(scope="module")
def eps():
    return pp.generate_split(60, "stream", 3, 4)


def test_samples_contain_exactly_the_facts_seen_so_far(eps):
    ss = make_samples(eps)
    assert len(ss) == sum(1 for e in eps for p in e["pages"] if p["question"])
    for s in ss:
        e = next(x for x in eps if x["id"] == s["ep"])
        assert len(s["facts"]) == sum(len(pg["edges"]) for pg in e["pages"][:s["page"] + 1])


def test_merged_episode_is_one_page_with_the_same_answer(eps):
    for m in merge_per_question(eps)[:30]:
        pp.validate_episode  # merged episodes are not generator output; check the semantics directly
        pg = m["pages"][0]
        reach = set(pp._bfs(pp._adj(pg["edges"]), [m["root"]]))
        q = pg["question"]
        assert q["target"] in reach and q["neg"] not in reach
    b = collate_paged(merge_per_question(eps)[:4], key_gen=torch.Generator().manual_seed(0))
    assert b["K"] == 1 and b["turns"][0]["has_q"].all()


def test_collate_stream_and_models_run(eps):
    ss = make_samples(eps)[:8]
    b = collate_stream(ss, key_gen=torch.Generator().manual_seed(0))
    assert b["fs"].shape[0] == 8 and b["fm"].sum(1).tolist() == [len(s["facts"]) for s in ss]
    for arch in mb.ARCHS:
        m = mb.build(arch, 0)
        lg = m(b)
        assert lg.shape == (8, 2) and torch.isfinite(lg).all()
        assert 60_000 < mb.count(m) < 200_000, (arch, mb.count(m))   # learned 64-dim names add ~65k
        m(b).sum().backward()


def test_smoke_training_and_budgeted_flags(tmp_path):
    out = tmp_path / "r"
    assert ts.main(["--arch", "gru", "--run-name", "s", "--n-train", "30", "--n-valid", "15", "--epochs", "1",
                    "--out-root", str(out)]) == 0
    m, meta = ts.load_stream_model(next(out.iterdir()) / "best.pt")
    assert meta["args"]["arch"] == "gru"
    out2 = tmp_path / "u"
    assert tb.main(["--run-name", "u", "--sup", "W1", "--merged", "--n-train", "24", "--n-valid", "12", "--epochs", "1",
                    "--batch-size", "8", "--out-root", str(out2)]) == 0
    m, meta = tb.load_budgeted_model(next(out2.iterdir()) / "best.pt")
    assert not m.use_store and meta["args"]["merged"]


def test_reach_labels_match_bfs(eps):
    ss = make_samples(eps)[:12]
    b = collate_stream(ss, key_gen=torch.Generator().manual_seed(0))
    for i, s in enumerate(ss):
        reach = set(pp._bfs(pp._adj([list(f) for f in s["facts"]]), [s["root"]]))
        for j, (u, v) in enumerate(s["facts"]):
            assert b["reach_s"][i, j] == float(u in reach) and b["reach_d"][i, j] == float(v in reach)
        assert b["reach_s"][i, len(s["facts"]):].sum() == 0


@pytest.mark.parametrize("arch", sorted(mb.ARCHS))
def test_probe_head_and_edge_mask_train(arch, eps):
    b = collate_stream(make_samples(eps)[:6], key_gen=torch.Generator().manual_seed(0))
    m = mb.build(arch, 0, edge_mask=(arch == "transformer"))
    lg, pr = m(b, aux=True)
    assert lg.shape == (6, 2) and pr.shape[:2] == b["fm"].shape and pr.shape[-1] == 2
    (lg.sum() + pr[b["fm"]].sum()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.probe is not None


def test_edge_mask_blocks_unconnected_facts():
    m = mb.build("transformer", 0, edge_mask=True)
    b = {"fm": torch.tensor([[1, 1, 1, 0]], dtype=torch.bool), "fs_id": torch.tensor([[1, 2, 5, 0]]),
         "fd_id": torch.tensor([[2, 3, 6, 0]]), "root_id": torch.tensor([1]), "opt_id": torch.tensor([[3, 9]])}
    allowed = ~m._share_mask(b)[0]                       # head 0, [S, S]
    assert allowed[0, 1] and allowed[1, 0]               # facts (1,2) and (2,3) share entity 2
    assert not allowed[0, 2] and not allowed[2, 0]       # fact (5,6) is disconnected
    assert allowed[4, 0] and not allowed[4, 1]           # root 1 sees fact (1,2) only
    assert not allowed[0, 3] and allowed[3, 3]           # padding is never a key, always its own
    assert allowed[6, 6] and not allowed[6, 0]           # option 9 touches nothing but itself
