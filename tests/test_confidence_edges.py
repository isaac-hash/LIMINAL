"""Tests for the confidence-edges experiment (exp/confidence-edges)."""

import numpy as np
import torch

from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prosqa_noisy import (CONDITIONS, bfs_decision, distort, edge_posteriors,
                                   generate_raw_split, observed_edges, to_records)
from src.data.prosqa_official import build_official_vocab
from src.models.model import ReasoningModel
from src.utils.config import load_config

CFG = "configs/experiments/official_n32.yaml"


def _model(mode, processor="liminal", vocab=None):
    over = {"aggregation": "max", "relation_edge_value": mode}
    if processor == "gin":
        over.update({"processor": "gin", "processor_tied": True, "processor_width": 64})
    cfg = load_config(CFG, {"model": over})
    return ReasoningModel(config=cfg.model, vocab=vocab)


def _batch(recs, vocab):
    ds = ReasoningDataset(recs, vocab)
    return collate_reasoning_batch([ds[i] for i in range(len(ds))])


def test_extractor_is_calibrated():
    raw = generate_raw_split(400, 7)
    cs = np.array([c for r in raw for _, _, c, _ in r["mentions"]])
    ts = np.array([t for r in raw for _, _, _, t in r["mentions"]])
    for lo in (0.2, 0.4, 0.6, 0.8):
        sel = (cs >= lo) & (cs < lo + 0.2)
        assert abs(ts[sel].mean() - (lo + 0.1)) < 0.04


def test_labels_balanced_and_clean_bfs_exact():
    raw = generate_raw_split(200, 3)
    recs = to_records(raw, "clean", "test", 0)
    ones = sum(r["ground_truth"] for r in recs)
    assert ones == 100
    assert all(bfs_decision(r, "clean") == 1.0 for r in raw)


def test_records_are_identical_across_conditions_except_edges():
    raw = generate_raw_split(20, 3)
    a = to_records(raw, "binary", "test", 5)
    b = to_records(raw, "conf", "test", 5)
    assert [r["ground_truth"] for r in a] == [r["ground_truth"] for r in b]
    assert [r["meta"]["options"] for r in a] == [r["meta"]["options"] for r in b]


def test_confidence_edges_noisy_or_and_count_unchanged():
    raw = generate_raw_split(8, 11)
    recs = {c: to_records(raw, c, "test", 0) for c in CONDITIONS}
    vocab = build_official_vocab([r for rs in recs.values() for r in rs], 32)
    m_conf = _model("confidence", vocab=vocab)
    m_cnt = _model("count", vocab=vocab)
    bc = _batch(recs["conf"], vocab)
    E = m_conf._build_relation_edges(bc["facts"], bc["fact_mask"], torch.float32)[..., 0]
    assert float(E.min()) >= 0.0 and float(E.max()) < 1.0
    # One nonzero entry per distinct mentioned pair.
    r = raw[0]
    nz = int((E[0] > 0).sum())
    assert nz == len({(s, d) for s, d, _ in observed_edges(r, "conf")})
    # count mode on binary data: E is exactly the 0/1 adjacency
    bb = _batch(recs["binary"], vocab)
    E2 = m_cnt._build_relation_edges(bb["facts"], bb["fact_mask"], torch.float32)[..., 0]
    assert set(E2.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal((E > 0), (E2 > 0))  # same pairs, different weights


def test_noisy_or_value_for_repeated_mentions():
    vocab_recs = to_records(generate_raw_split(2, 1), "conf", "t", 0)
    vocab = build_official_vocab(vocab_recs, 32)
    m = _model("confidence", vocab=vocab)
    facts = [{"type": "relation", "entity": "e1", "key": "e2", "value": 50, "op": "none"},
             {"type": "relation", "entity": "e1", "key": "e2", "value": 80, "op": "none"},
             {"type": "entity", "entity": "e1", "key": "concept", "value": 1, "op": "none"},
             {"type": "attribute", "entity": "e1", "key": "query_opt0", "value": 1, "op": "e2"},
             {"type": "attribute", "entity": "e1", "key": "query_opt1", "value": 1, "op": "e3"}]
    rec = [{"id": "x", "task_family": "prosqa", "ground_truth": 0, "difficulty": {}, "proof_trace": [],
            "input_facts": facts, "meta": {}}]
    b = _batch(rec, vocab)
    E = m._build_relation_edges(b["facts"], b["fact_mask"], torch.float32)[0, ..., 0]
    i, j = vocab.entities["e1"] % 32, vocab.entities["e2"] % 32
    assert abs(float(E[i, j]) - (1 - 0.5 * 0.2)) < 1e-5
    assert float(E.sum() - E[i, j]) == 0.0


def test_forward_and_backward_both_processors():
    raw = generate_raw_split(6, 2)
    for cond, mode in (("conf", "confidence"), ("binary", "count")):
        recs = to_records(raw, cond, "t", 0)
        vocab = build_official_vocab(recs, 32)
        for proc in ("liminal", "gin"):
            m = _model(mode, proc, vocab)
            b = _batch(recs, vocab)
            logits, _ = m(b["facts"], b["fact_mask"])
            assert logits.shape == (6, 2)
            torch.nn.functional.cross_entropy(logits, b["label"]).backward()


def test_posterior_and_distortion():
    raw = generate_raw_split(30, 4)
    for r in raw:
        p = edge_posteriors(r)
        assert p.shape == (r["num_nodes"], r["num_nodes"])
        assert np.all((p >= 0) & (p <= 1)) and np.all(np.diag(p) == 0)
    d = distort(raw, 0.5)
    assert all(c2 >= c1 for r1, r2 in zip(raw, d)
               for (_, _, c1, _), (_, _, c2, _) in zip(r1["mentions"], r2["mentions"]))
