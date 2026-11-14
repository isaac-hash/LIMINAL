"""Invariants of the Stage 4 synthetic ProsQA generator and OOD loader."""
import random
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.prosqa_official import build_official_vocab, check_example_consistency, load_prosqa_official  # noqa: E402
from src.data.prosqa_synth import (  # noqa: E402
    SynthGenerationError, generate_example, generate_split, validate_example, write_split,
)
from src.evaluation.official_eval import bfs_oracle  # noqa: E402
from scripts.train_official import indegree_info  # noqa: E402


@pytest.mark.parametrize("hops,nodes", [(1, 4), (3, 23), (6, 23), (12, 32), (24, 64), (6, 128)])
def test_examples_valid_and_text_consistent(hops, nodes):
    for ex in generate_split(hops, nodes, 30, seed=0):
        validate_example(ex, hops)
        assert check_example_consistency(ex) == []
        assert len(ex["idx_to_symbol"]) == nodes


def test_deterministic_and_seed_sensitive():
    assert generate_split(5, 24, 5, seed=1) == generate_split(5, 24, 5, seed=1)
    assert generate_split(5, 24, 5, seed=1) != generate_split(5, 24, 5, seed=2)


def test_too_few_nodes_rejected():
    with pytest.raises(ValueError):
        generate_example(10, 20, random.Random(0))


def test_validator_catches_reachable_negative():
    ex = generate_example(3, 12, random.Random(0))
    ex["edges"].append([ex["root"], ex["neg_target"]])
    with pytest.raises(SynthGenerationError):
        validate_example(ex, 3)


def test_through_official_loader_oracle_and_no_indegree_shortcut(tmp_path):
    p = write_split(tmp_path / "x_synth.json", generate_split(8, 40, 50, seed=3))
    recs = load_prosqa_official(p, num_slots=64, seed=0, bidirectional=False)
    assert bfs_oracle(recs)["acc"] == 1.0
    assert all(v["tied"] for v in indegree_info(recs).values())
    assert {r["difficulty"]["num_hops"] for r in recs} == {8}
    build_official_vocab(recs, num_slots=64)  # bijection guard


def test_slot_expansion_is_exactly_equivariant():
    """Adding empty slots must not change logits (Stage 3 seed-0 checkpoint)."""
    run = REPO / "results/official/stage3_full_runs/full_seed0_20261113T161658Z"
    if not (run / "best.pt").exists():
        pytest.skip("Stage 3 checkpoint not present")
    from scripts.train_official import reverse_relation_facts
    from src.evaluation.ood import expanded_equivalence_check
    vocab = torch.load(run / "vocab.pt", weights_only=False)
    recs = lambda _: reverse_relation_facts(load_prosqa_official(  # noqa: E731
        REPO / "DATA/PROSQA/prosqa_valid.json", num_slots=32, seed=0,
        max_samples=64, bidirectional=False))
    out = expanded_equivalence_check(run / "best.pt", vocab, recs, num_slots=64)
    assert out["within_atol"] and out["pred_agreement"] == 1.0
