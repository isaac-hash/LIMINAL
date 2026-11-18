"""Stage 6 text renderer: levels, name pools, templates, distractors, noise, round trip."""
import json
import random
import re
from pathlib import Path

import pytest

from src.data import prosqa_text as pt
from src.data.prosqa_synth import generate_split

REPO = Path(__file__).resolve().parents[1]
VALID = REPO / "DATA/PROSQA/prosqa_valid.json"
pytestmark = pytest.mark.skipif(not VALID.exists(), reason="official data missing")


@pytest.fixture(scope="module")
def valid():
    return json.loads(VALID.read_text())[:120]


@pytest.fixture(scope="module")
def synth():
    return generate_split(24, 64, 20, seed=3)


def _same_graph(p, r):
    return sorted(map(tuple, p["edges"])) == sorted(map(tuple, r["edges"])) and p["root"] == r["root"]


@pytest.mark.parametrize("level", pt.LEVELS)
def test_round_trip_and_labels(level, valid, synth):
    for split, data in (("valid", valid), ("synth", synth)):
        for r in pt.render_split(data, level, split):
            p = pt.inverse_parse(r)
            assert not p["unmatched"] and not p["ambiguous"], (level, p["unmatched"][:2], p["ambiguous"][:2])
            assert _same_graph(p, r)
            names = r["names"]
            assert [names[i] for i in p["options"]] == r["options"]
            correct = r["options"][r["label"]]
            assert correct == names[r["target"]] and r["options"][1 - r["label"]] == names[r["neg_target"]]


def test_t0_is_verbatim(valid):
    for ex, r in zip(valid, pt.render_split(valid, "T0", "valid")):
        assert r["text"] == ex["question"] and r["names"] == ex["idx_to_symbol"]


def test_deterministic(valid):
    a = pt.render_split(valid[:10], "T3", "valid", seed=0)
    b = pt.render_split(valid[:10], "T3", "valid", seed=0)
    c = pt.render_split(valid[:10], "T3", "valid", seed=1)
    assert [x["text"] for x in a] == [x["text"] for x in b]
    assert [x["text"] for x in a] != [x["text"] for x in c]


def test_name_pools_disjoint_and_used(valid):
    tr, ev = pt.POOLS["train"], pt.POOLS["eval"]
    assert not set(tr["concept"]) & set(ev["concept"]) and not set(tr["person"]) & set(ev["person"])
    assert len(tr["concept"]) == pt.N_TRAIN_NAMES and len(ev["concept"]) == pt.N_EVAL_NAMES
    for split, pool in (("train", tr), ("valid", ev), ("test", ev)):
        for r in pt.render_split(valid[:20], "T1", split):
            assert set(r["names"]) <= set(pool["concept"]) | set(pool["person"])


def test_held_templates_disjoint(valid):
    held = [pt._template_regex(t["t"]) for t in pt.ISA_HELD + pt.PERSON_HELD]
    train = [pt._template_regex(t["t"]) for t in pt.ISA_TRAIN + pt.PERSON_TRAIN]
    for r in pt.render_split(valid, "T1", "valid"):
        assert all(s["template"][1] != "h" for s in r["sentences"])
        assert not any(h.match(s["text"]) for s in r["sentences"] for h in held)
    for r in pt.render_split(valid, "T1held", "valid"):
        assert all(s["template"][1] == "h" for s in r["sentences"])
        assert not any(t.match(s["text"]) for s in r["sentences"] for t in train)


def test_reversed_templates_present():
    assert sum(t["rev"] for t in pt.ISA_TRAIN) == 4 and sum(t["rev"] for t in pt.ISA_HELD) == 2


def test_distractors_safe(valid):
    for r in pt.render_split(valid, "T2", "valid"):
        isa = [s for s in r["sentences"] if s["kind"] == "isa"]
        dis = [s for s in r["sentences"] if s["kind"] == "distractor"]
        assert len(isa) == len(r["edges"])
        assert len(dis) == max(1, round(pt.DISTRACTOR_FRAC * len(r["edges"])))
        banned = {r["root"], r["target"], r["neg_target"]}
        for s in dis:
            negated = dict(pt.DISTRACT_CONCEPT + pt.DISTRACT_PERSON)[s["template"]]
            if negated:
                x, y = s["entities"]
                assert x not in banned and y not in banned
                assert y not in pt.reachable(len(r["names"]), r["edges"], x)


def test_t3_typos_are_edit1_and_unambiguous(valid):
    n_typo = n_mentions = 0
    for r in pt.render_split(valid, "T3", "valid"):
        forms = {f.lower() for w in r["names"] for f in (w, pt.plural(w))}
        for s in r["sentences"]:
            n_mentions += 2
            for wrong, node in s["typos"].items():
                n_typo += 1
                right = r["names"][node]
                assert pt.edit1(wrong.lower(), right.lower()) or pt.edit1(wrong.lower(), pt.plural(right).lower())
                assert wrong.lower() not in forms
    assert 0.02 < n_typo / n_mentions < 0.09


def test_steps_follow_proof(valid):
    for r in pt.render_split(valid, "T1", "valid"):
        by_text = {s["text"]: s["edge"] for s in r["sentences"]}
        chain = [by_text[t] for t in r["steps"]]
        assert chain[0][0] == r["root"] and chain[-1][1] == r["target"]
        assert all(a[1] == b[0] for a, b in zip(chain, chain[1:]))


def test_label_balance(valid):
    labels = [r["label"] for r in pt.render_split(valid, "T2", "valid")]
    assert 0.35 < sum(labels) / len(labels) < 0.65


def test_tokenize():
    assert pt.tokenize("Every zorpus is a grex. Is Tom a grex, or a zorpus?") == [
        "Every", "zorpus", "is", "a", "grex", ".", "Is", "Tom", "a", "grex", ",", "or", "a", "zorpus", "?"]
