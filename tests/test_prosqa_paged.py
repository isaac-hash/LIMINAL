"""Stage 7.0: paged reachability generator, oracles, probes and batching."""
import copy
import json
import random
from pathlib import Path

import pytest
import torch

from src.data import prosqa_paged as pp
from src.data.prosqa_paged_batch import batches_by_k, collate_paged

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def eps():
    return pp.generate_split(200, "unit", 2, 5)


def test_deterministic_and_valid(eps):
    again = pp.generate_split(200, "unit", 2, 5)
    assert json.dumps(eps) == json.dumps(again)
    assert pp.generate_split(5, "other", 2, 5)[0] != eps[0]
    for e in eps:
        pp.validate_episode(e)
        assert all(len(p["entities"]) <= pp.MAX_PAGE_NODES for p in e["pages"])
        assert e["pages"][0]["question"]["span"] == 0


def test_portals_used_once_and_only_as_sources(eps):
    for e in eps:
        seen: dict[int, int] = {}
        for p, pg in enumerate(e["pages"]):
            sources = {g["source"] for g in pg["regions"]}
            for v in pg["entities"]:
                if v in seen:
                    assert v in sources and seen[v] < p
                    assert sum(v in q["entities"] for q in e["pages"]) == 2
                seen.setdefault(v, p)


def test_options_tied_and_sinks(eps):
    for e in eps:
        for pg in e["pages"]:
            q = pg["question"]
            if not q:
                continue
            indeg = {q["target"]: 0, q["neg"]: 0}
            for s, d in pg["edges"]:
                assert s not in indeg
                if d in indeg:
                    indeg[d] += 1
            assert indeg[q["target"]] == indeg[q["neg"]] >= 1


def test_oracles(eps):
    full = [r for e in eps for r in pp.oracle_stream(e)]
    none = [r for e in eps for r in pp.oracle_stream(e, memory=False)]
    assert all(c == 1.0 for _, c in full)
    assert all(c == (1.0 if s == 0 else 0.5) for s, c in none)
    assert any(s >= 2 for s, _ in full)


def test_capacity_oracle_is_bounded_by_count(eps):
    for cap in (2, 8, 1000):
        sim = sum(c for e in eps for _, c in pp.oracle_stream(e, cap=cap))
        pred = sum(c for e in eps for _, c in pp.capacity_prediction(e, cap))
        assert pred <= sim + 1e-9
    assert sim == pred == sum(1 for e in eps for p in e["pages"] if p["question"])


def test_validator_catches_tampering(eps):
    e = copy.deepcopy(next(x for x in eps if x["pages"][1]["question"]))
    q = e["pages"][1]["question"]
    e["pages"][1]["edges"].append([q["pivot"], q["neg"]])     # negative option becomes reachable
    with pytest.raises(pp.PagedGenerationError):
        pp.validate_episode(e)
    e = copy.deepcopy(eps[0])
    e["pages"][0]["edges"].append(list(reversed(e["pages"][0]["edges"][0])))   # cycle
    with pytest.raises(pp.PagedGenerationError):
        pp.validate_episode(e)


def test_rule_probes_at_chance():
    eps = pp.generate_split(1500, "probe", 2, 4)
    feats = [f for e in eps for f in pp.probe_features(e) if f["span"] >= 1]
    for name, v in pp.probe_scores(feats).items():
        if not name.startswith("mem_"):
            assert v["abs_dev"] <= 3.5 * 0.5 / v["n"] ** 0.5, (name, v)


def test_long_chain_cell():
    eps = pp.generate_split(5, "chain", 32, 32, policy="deepest", p_chain=1.0)
    assert max(p["question"]["span"] for e in eps for p in e["pages"] if p["question"]) == 31
    assert all(e["n_entities"] > 400 for e in eps)


def test_collate(eps):
    e = next(x for x in eps if x["K"] == 3 and x["pages"][1]["question"])
    b = collate_paged([e, e], key_gen=torch.Generator().manual_seed(0))
    assert b["K"] == 3 and len(b["turns"]) == 3
    for t, pg in enumerate(e["pages"]):
        tt = b["turns"][t]
        n = len(pg["entities"])
        assert tt["active"][0].sum() == n and (tt["gid"][0, :n] == torch.tensor(pg["entities"])).all()
        pos = {v: i for i, v in enumerate(pg["entities"])}
        assert tt["adj"][0].sum() == len(pg["edges"])
        for s, d in pg["edges"]:
            assert tt["adj"][0, pos[d], pos[s]] == 1                # receiver hears from sender
        assert (tt["role"][0] == 1).sum() == (1 if t == 0 else 0)
        q = pg["question"]
        assert bool(tt["has_q"][0]) == bool(q)
        if q:
            assert (tt["role"][0] == 2).sum() == 2
            assert [pg["entities"][int(tt["opt0"][0])], pg["entities"][int(tt["opt1"][0])]][q["label"]] == q["target"]
            assert tt["r0"][0, pos[q["pivot"]]] == 1 and tt["r0"][0, pos[q["neg_source"]]] == 0
    # one key per entity, the same on every page it appears; different episodes get different keys
    key_of = {}
    for tt in b["turns"]:
        for g, k in zip(tt["gid"][0].tolist(), tt["key"][0]):
            if g >= 0:
                assert torch.allclose(key_of.setdefault(g, k), k)
    assert not torch.allclose(b["turns"][0]["key"][0], b["turns"][0]["key"][1])
    assert all(abs(float(k.norm()) - 1) < 1e-5 for k in key_of.values())
    sw = collate_paged([e], swap_options=True)["turns"][1]
    assert int(sw["opt0"][0]) == int(b["turns"][1]["opt1"][0]) and int(sw["label"][0]) == int(b["turns"][1]["label"][0])
    assert collate_paged([e], no_edges=True)["turns"][0]["adj"].sum() == 0
    rw = collate_paged([e], rewire_seed=0)["turns"][0]["adj"]
    assert rw.sum() <= b["turns"][0]["adj"][0].sum() and not torch.equal(rw[0], b["turns"][0]["adj"][0])


def test_batches_group_by_k(eps):
    seen = 0
    for b in batches_by_k(eps, 16, True, random.Random(0)):
        assert all(len(t["active"]) == b["B"] for t in b["turns"])
        seen += b["B"]
    assert seen == len(eps)


def test_official_examples_as_single_pages():
    path = REPO / "DATA" / "PROSQA" / "prosqa_valid.json"
    if not path.exists():
        pytest.skip("official data not present")
    for x in json.loads(path.read_text(encoding="utf-8"))[:40]:
        e = pp.from_official(x)
        assert pp.oracle_stream(e) == [(0, 1.0)]
        q = e["pages"][0]["question"]
        sym = x["idx_to_symbol"]
        assert x["question"].rstrip().endswith(f"{sym[q['options'][0]]} or {sym[q['options'][1]]}?")
