"""Stage 6A: text batching, soft adjacency, invariances and guards of the text model."""
import json
import random
from pathlib import Path

import pytest
import torch

from src.data import prosqa_text as pt
from src.data.prosqa_text_batch import collate, encode_record, trigram_ids
from src.data.prosqa_synth import generate_split
from src.models.text_model import TextReasoner

REPO = Path(__file__).resolve().parents[1]
VALID = REPO / "DATA/PROSQA/prosqa_valid.json"
pytestmark = pytest.mark.skipif(not VALID.exists(), reason="official data missing")


@pytest.fixture(scope="module")
def valid():
    return json.loads(VALID.read_text())[:40]


def _cfg():
    from scripts.train_text import model_config
    return model_config()


@pytest.mark.parametrize("level", pt.LEVELS)
def test_encode_pairs_and_labels(level, valid):
    for r in pt.render_split(valid, level, "valid"):
        ex = encode_record(r)
        n_fact = len(r["sentences"])
        assert len(ex["pairs"]) == 2 * n_fact
        assert sum(p[4] for p in ex["pairs"]) == len(r["edges"])      # one positive per gold edge
        pos = {(p[2], p[3]) for p in ex["pairs"] if p[4]}
        assert pos == {tuple(e) for e in r["edges"]}
        assert [r["names"][k] for k in ex["opts"]] == r["options"]


def test_trigrams_deterministic():
    assert trigram_ids("Wumpus") == trigram_ids("wumpus") and min(trigram_ids("ab")) >= 1


def test_gold_adjacency_direction(valid):
    recs = [encode_record(r) for r in pt.render_split(valid, "T2", "valid")]
    b = collate(recs)
    tgt = TextReasoner.reach_targets(b["gold_adj"], b["root"], 8)[-1]
    for i, ex in enumerate(recs):
        good = ex["opts"][ex["label"]]
        bad = ex["opts"][1 - ex["label"]]
        assert tgt[i, good] == 1 and tgt[i, bad] == 0


def test_soft_adjacency_only_on_co_mentions(valid):
    torch.manual_seed(0)
    m = TextReasoner(_cfg(), "liminal")
    ex = encode_record(pt.render_split(valid[:1], "T2", "valid")[0])
    b = collate([ex])
    _, info = m(b)
    E = info["E_learned"][0]
    cand = torch.zeros_like(E, dtype=torch.bool)
    cand[b["p_y"], b["p_x"]] = True
    assert (E[~cand] == 0).all() and (E[cand] > 0).all() and (E <= 1).all()
    # a pair named by one sentence: E = sigmoid of that sentence's score
    p = torch.sigmoid(info["pair_logit"])
    counts = {}
    for y, x in zip(b["p_y"].tolist(), b["p_x"].tolist()):
        counts[(y, x)] = counts.get((y, x), 0) + 1
    for k, (y, x) in enumerate(zip(b["p_y"].tolist(), b["p_x"].tolist())):
        if counts[(y, x)] == 1:
            assert torch.isclose(E[y, x], p[k], atol=1e-5)


@pytest.mark.parametrize("proc", ["liminal", "gin_soft"])
def test_sentence_order_invariance(proc, valid):
    torch.manual_seed(0)
    m = TextReasoner(_cfg(), proc).eval()
    r = pt.render_split(valid[:1], "T2", "valid")[0]
    r2 = dict(r)
    r2["sentences"] = list(r["sentences"])
    random.Random(1).shuffle(r2["sentences"])
    with torch.no_grad():
        a, _ = m(collate([encode_record(r)]))
        c, _ = m(collate([encode_record(r2)]))
    assert torch.allclose(a, c, atol=1e-5)


def test_gold_and_none_edge_sources(valid):
    torch.manual_seed(0)
    m = TextReasoner(_cfg(), "liminal").eval()
    b = collate([encode_record(r) for r in pt.render_split(valid[:4], "T2", "valid")])
    m.edge_source = "gold"
    _, info = m(b)
    assert torch.equal(info["E"], b["gold_adj"])
    m.edge_source = "none"
    _, info = m(b)
    assert (info["E"] == 0).all()


def test_slot_count_grows(valid):
    torch.manual_seed(0)
    m = TextReasoner(_cfg(), "gin_soft").eval()
    recs = [encode_record(r) for r in pt.render_split(generate_split(6, 64, 2, seed=5), "T2", "synth")]
    b = collate(recs)
    assert b["N"] == 64
    with torch.no_grad():
        logits, _ = m(b)
    assert logits.shape == (2, 2)


def test_soft_gin_matches_hard_gin_on_binary_edges():
    from src.models.baselines import BaselineProcessor
    import dataclasses
    cfg = dataclasses.replace(_cfg(), processor="gin", processor_tied=True, processor_width=32)
    torch.manual_seed(0)
    hard = BaselineProcessor(cfg)
    soft = BaselineProcessor(cfg, soft_edges=True)
    soft.load_state_dict(hard.state_dict())
    V = torch.randn(2, 6, cfg.latent_dim)
    E = (torch.rand(2, 6, 6, 1) > 0.6).float()
    A = torch.ones(2, 6)
    assert torch.allclose(hard(V, E, A)[1]["V_final"], soft(V, E, A)[1]["V_final"], atol=1e-6)


def test_trainer_refuses_test():
    from scripts.train_text import load_split
    with pytest.raises(PermissionError):
        load_split("test", "T2")
