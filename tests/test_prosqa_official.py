"""Tests for the leak-free official ProsQA loader (src/data/prosqa_official.py)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prosqa_official import (
    ProsQAConsistencyError,
    build_official_vocab,
    check_example_consistency,
    load_prosqa_official,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "DATA" / "PROSQA"
VALID = DATA_DIR / "prosqa_valid.json"

pytestmark = pytest.mark.skipif(not VALID.exists(), reason="ProsQA data not present")


def _raw(n: int = 40) -> list[dict]:
    with open(VALID, "r", encoding="utf-8") as f:
        return json.load(f)[:n]


def _write(tmp_path: Path, examples: list[dict], name: str = "prosqa_valid.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(examples), encoding="utf-8")
    return p


def test_same_seed_identical_records() -> None:
    a = load_prosqa_official(VALID, seed=3, max_samples=50)
    b = load_prosqa_official(VALID, seed=3, max_samples=50)
    assert a == b


def test_different_seed_changes_permutation() -> None:
    a = load_prosqa_official(VALID, seed=0, max_samples=50)
    b = load_prosqa_official(VALID, seed=1, max_samples=50)
    roots_a = [r["meta"]["root"] for r in a]
    roots_b = [r["meta"]["root"] for r in b]
    assert roots_a != roots_b
    # Structure is unchanged: same number of facts and hops per example.
    assert [len(r["input_facts"]) for r in a] == [len(r["input_facts"]) for r in b]
    assert [r["difficulty"] for r in a] == [r["difficulty"] for r in b]


def test_record_schema_and_query_facts() -> None:
    recs = load_prosqa_official(VALID, max_samples=20)
    raw = _raw(20)
    for r, ex in zip(recs, raw):
        assert set(r) >= {"id", "task_family", "ground_truth", "difficulty", "proof_trace", "input_facts"}
        assert r["task_family"] == "prosqa"
        assert r["ground_truth"] in (0, 1)
        assert r["difficulty"] == {"num_hops": len(ex["steps"]), "dataset": "prosqa"}
        assert r["proof_trace"] == ex["steps"]
        q0, q1 = r["input_facts"][-2:]
        assert q0["key"] == "query_opt0" and q1["key"] == "query_opt1"
        assert q0["entity"] == q1["entity"] == r["meta"]["root"]
        correct = (q0["op"], q1["op"])[r["ground_truth"]]
        assert correct == r["meta"]["target"]
        assert {q0["op"], q1["op"]} == {r["meta"]["target"], r["meta"]["neg_target"]}


def test_no_filtering_every_edge_present() -> None:
    """Every JSON edge yields a forward relation (and reverse when bidirectional)."""
    for bidir in (True, False):
        recs = load_prosqa_official(VALID, max_samples=20, bidirectional=bidir)
        for r, ex in zip(recs, _raw(20)):
            rels = [(f["entity"], f["key"]) for f in r["input_facts"] if f["type"] == "relation"]
            assert len(rels) == len(set(rels))
            expected = len(ex["edges"]) * (2 if bidir else 1)
            assert len(rels) == expected
            # The negative option occurs in at least one relation (legacy leak absent).
            assert any(r["meta"]["neg_target"] in rel for rel in rels)


def test_node_count_guard_raises(tmp_path: Path) -> None:
    ex = _raw(1)[0]
    assert len(ex["idx_to_symbol"]) > 8
    with pytest.raises(ValueError, match="num_slots"):
        load_prosqa_official(_write(tmp_path, [ex]), num_slots=8)


def test_vocab_bijection() -> None:
    recs = load_prosqa_official(VALID, max_samples=30)
    vocab = build_official_vocab(recs, num_slots=32)
    slots = sorted(vocab.entities[f"e{k}"] % 32 for k in range(32))
    assert slots == list(range(32))
    assert set(vocab.entities) - {"<PAD>", "<UNK>"} == {f"e{k}" for k in range(32)}
    # Vocabulary does not depend on which records were passed.
    other = build_official_vocab(load_prosqa_official(VALID, seed=9, max_samples=3), num_slots=32)
    assert (vocab.entities, vocab.keys, vocab.ops, vocab.fact_types) == (
        other.entities, other.keys, other.ops, other.fact_types)


def test_vocab_rejects_foreign_entity_token() -> None:
    recs = copy.deepcopy(load_prosqa_official(VALID, max_samples=2))
    recs[0]["input_facts"][0]["entity"] = "wumpus"
    with pytest.raises(AssertionError, match="non-local"):
        build_official_vocab(recs, num_slots=32)


def test_no_person_or_nonsense_names_in_entity_tokens() -> None:
    raw = _raw(40)
    symbols = {s.lower() for ex in raw for s in ex["idx_to_symbol"]}
    recs = load_prosqa_official(VALID, max_samples=40)
    local = re.compile(r"^e\d+$")
    for r in recs:
        for f in r["input_facts"]:
            for tok in (f["entity"], f["key"], f["op"]):
                assert tok.lower() not in symbols, tok
            assert local.match(f["entity"])
            if f["type"] == "relation":
                assert local.match(f["key"])
            if f["key"].startswith("query_opt"):
                assert local.match(f["op"])


def test_nodes_get_distinct_local_names() -> None:
    for r, ex in zip(load_prosqa_official(VALID, max_samples=40), _raw(40)):
        names = {f["entity"] for f in r["input_facts"]} | {
            f["key"] for f in r["input_facts"] if f["type"] == "relation"}
        nodes_in_edges = {n for e in ex["edges"] for n in e}
        assert len(names) == len(nodes_in_edges)


def test_label_balance() -> None:
    for n in (20, 51, 300):
        recs = load_prosqa_official(VALID, max_samples=n)
        frac = sum(r["ground_truth"] for r in recs) / len(recs)
        assert 0.45 <= frac <= 0.55


def test_edges_match_question_text() -> None:
    for ex in _raw(300):
        assert check_example_consistency(ex) == []


def test_consistency_guard_raises_on_mismatch(tmp_path: Path) -> None:
    exs = _raw(3)
    exs[1] = copy.deepcopy(exs[1])
    exs[1]["edges"] = exs[1]["edges"][:-1]
    path = _write(tmp_path, exs)
    with pytest.raises(ProsQAConsistencyError):
        load_prosqa_official(path)
    recs = load_prosqa_official(path, strict_consistency=False)
    assert recs[0]["meta"]["split_inconsistent_count"] == 1


def test_records_collate() -> None:
    recs = load_prosqa_official(VALID, max_samples=8)
    vocab = build_official_vocab(recs)
    ds = ReasoningDataset(recs, vocab)
    batch = collate_reasoning_batch([ds[i] for i in range(len(ds))])
    assert batch["facts"].shape[0] == 8 and batch["facts"].shape[2] == 5
    # No UNK tokens anywhere.
    assert not (batch["facts"][..., :3][batch["fact_mask"] > 0] == 1).any()


def test_split_name_in_ids(tmp_path: Path) -> None:
    path = _write(tmp_path, _raw(2), name="prosqa_test.json")
    recs = load_prosqa_official(path)
    assert all(r["id"].startswith("prosqa_test_") and r["meta"]["split"] == "test" for r in recs)
