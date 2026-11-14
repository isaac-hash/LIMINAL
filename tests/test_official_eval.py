"""Tests for the official ProsQA evaluation harness and leakage probes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.data.prosqa_official import build_official_vocab, load_prosqa_official
from src.evaluation.official_eval import (
    TestSplitAccessError,
    bfs_oracle,
    bootstrap_ci,
    check_query_slots,
    evaluate_official,
    run_leakage_probes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID = REPO_ROOT / "DATA" / "PROSQA" / "prosqa_valid.json"
ITER4_CONFIG = REPO_ROOT / "results" / "iteration_4" / "config.yaml"

pytestmark = pytest.mark.skipif(not VALID.exists(), reason="ProsQA data not present")


class ConstantModel(nn.Module):
    """Always predicts ``cls``; returns (logits, info) like ReasoningModel."""

    def __init__(self, cls: int = 0) -> None:
        super().__init__()
        self.cls = cls
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, facts: torch.Tensor, fact_mask: torch.Tensor):
        logits = torch.zeros(facts.shape[0], 2)
        logits[:, self.cls] = 1.0
        return logits, {}


class FirstFactOracle(nn.Module):
    """Predicts label 1 iff the first fact's entity id is odd (arbitrary, deterministic)."""

    def forward(self, facts: torch.Tensor, fact_mask: torch.Tensor):
        odd = (facts[:, 0, 1] % 2).float()
        return torch.stack([1 - odd, odd], dim=1), {}


@pytest.fixture(scope="module")
def valid_records() -> list[dict]:
    return load_prosqa_official(VALID)


def _write_test_split(tmp_path: Path, n: int = 4) -> Path:
    with open(VALID, "r", encoding="utf-8") as f:
        raw = json.load(f)[:n]
    p = tmp_path / "prosqa_test.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    return p


def test_test_split_guard_raises(valid_records: list[dict], tmp_path: Path) -> None:
    recs = valid_records[:8]
    vocab = build_official_vocab(recs)
    with pytest.raises(TestSplitAccessError):
        evaluate_official(ConstantModel(), recs, vocab, split_name="test")
    # Test records cannot be smuggled in under another split name.
    test_recs = load_prosqa_official(_write_test_split(tmp_path))
    with pytest.raises(TestSplitAccessError):
        evaluate_official(ConstantModel(), test_recs, vocab, split_name="valid")
    res = evaluate_official(ConstantModel(), test_recs, vocab, split_name="test", allow_test=True)
    assert res["n"] == len(test_recs)


def test_per_hop_breakdown_tiny_model(valid_records: list[dict]) -> None:
    recs = valid_records[:120]
    vocab = build_official_vocab(recs)
    model = FirstFactOracle()
    res = evaluate_official(model, recs, vocab, batch_size=16)
    # Recompute by hand.
    from src.data.dataset import ReasoningDataset
    ds = ReasoningDataset(recs, vocab)
    preds = [int(ds[i]["facts"][0, 1].item() % 2) for i in range(len(ds))]
    labels = [r["ground_truth"] for r in recs]
    acc = sum(p == y for p, y in zip(preds, labels)) / len(recs)
    assert res["accuracy"] == pytest.approx(acc)
    assert res["predictions"] == preds
    assert res["n"] == len(recs)
    lo, hi = res["ci95"]
    assert lo <= res["accuracy"] <= hi
    assert set(res["per_hop"]) >= {3, 4, 5, 6}
    total = 0
    for hop, h in res["per_hop"].items():
        idx = [i for i, r in enumerate(recs) if r["difficulty"]["num_hops"] == hop]
        assert h["n"] == len(idx)
        total += h["n"]
        if idx:
            assert h["acc"] == pytest.approx(sum(preds[i] == labels[i] for i in idx) / len(idx))
    assert total == len(recs)


def test_constant_model_balanced_accuracy(valid_records: list[dict]) -> None:
    recs = valid_records[:100]
    vocab = build_official_vocab(recs)
    model = ConstantModel(1)
    model.train()
    res = evaluate_official(model, recs, vocab)
    assert res["balanced_accuracy"] == pytest.approx(0.5)
    frac1 = sum(r["ground_truth"] for r in recs) / len(recs)
    assert res["accuracy"] == pytest.approx(frac1)
    assert model.training, "evaluate_official must restore the training flag"


def test_bootstrap_ci_deterministic() -> None:
    import numpy as np
    x = (np.arange(200) % 3 == 0).astype(float)
    assert bootstrap_ci(x) == bootstrap_ci(x)


def test_leakage_probes_near_chance_on_valid(valid_records: list[dict]) -> None:
    """Every probe that is not a known source-data structural bias is at chance.

    The degree / fact-count probes (and fact-list position, which follows from
    mention counts) reflect ProsQA's own graph structure: the target has a
    lower in-degree than the negative option more often than not.  They are
    asserted separately to match the raw-JSON statistic.
    """
    probes = run_leakage_probes(valid_records)
    for name in ("majority_class", "option_in_relation", "option_has_is_a",
                 "option_larger_local_index", "option_earlier_in_fact_list",
                 "position_given_equal_mentions"):
        assert probes[name]["within_chance_band"], (name, probes[name])
    # Legacy leak: option-appears-in-relation must be uninformative (all ties).
    assert probes["option_in_relation"]["tie_rate"] == 1.0


def test_bfs_oracle_forward_facts_is_perfect() -> None:
    recs = load_prosqa_official(VALID, bidirectional=False)
    res = bfs_oracle(recs, directed=True)
    assert res["acc"] == 1.0 and res["ambiguous"] == 0 and res["strict_errors"] == 0


def test_bfs_oracle_bidirectional_loses_direction(valid_records: list[dict]) -> None:
    res = bfs_oracle(valid_records, directed=True)
    assert res["strict_errors"] == 0
    assert res["ambiguous"] > 0  # documented limitation of reverse facts


@pytest.mark.skipif(not ITER4_CONFIG.exists(), reason="iteration_4 config missing")
def test_reasoning_model_query_slots_match(valid_records: list[dict]) -> None:
    from src.models.model import ReasoningModel
    from src.utils.config import load_config

    torch.manual_seed(0)
    cfg = load_config(ITER4_CONFIG, overrides={"model": {"latent_slots": 32}})
    recs = valid_records[:16]
    vocab = build_official_vocab(recs, num_slots=32)
    model = ReasoningModel(config=cfg.model, vocab=vocab,
                           external_config=cfg.external if cfg.external.enabled else None)
    res = check_query_slots(model, recs, vocab, num_slots=32)
    assert res["all_ok"], res
    out = evaluate_official(model, recs, vocab)
    assert out["n"] == 16
