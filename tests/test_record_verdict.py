"""One `record` verdict per decide request (SUMMARY BS)."""
from pathlib import Path
import liminal_api.decide as D

_ENG = None


def _decide(claims, checks=(), **kw):
    global _ENG
    if _ENG is None:
        _ENG = D.Engine(Path(__file__).resolve().parents[1] / "models" / "api" / "decide_liminal.pt")
    return _ENG.decide(D.DecideRequest(claims=claims, checks=list(checks), **kw))


def _receipt(readers, values):
    return [{"quantity": q, "value": v, "source": r, "reliability": 0.95} for r in readers for q, v in values.items()]


GOOD = {"subtotal": 100, "tax": 10, "total": 110}


def test_agreeing_independent_readers_whose_figures_add_up_are_trusted():
    out = _decide(_receipt(["text", "image"], GOOD),
                  [{"kind": "sum", "quantities": ["subtotal", "tax"], "value": 110, "tolerance": 0, "source": "text"}])
    rec = out["record"]
    assert rec["trust"] == "trust", rec
    assert rec["fields"] == 3 and rec["trusted_fields"] == 3 and rec["checks"]["hold"] == 1


def test_one_reader_is_never_a_trusted_record():
    rec = _decide(_receipt(["text"], GOOD))["record"]
    assert rec["trust"] == "check"
    assert any("independent sources agree" in r for r in rec["reasons"])


def test_same_group_readers_count_once():
    claims = [dict(c, group="text route") for c in _receipt(["a", "b"], GOOD)]
    assert _decide(claims)["record"]["trust"] == "check"


def test_figures_that_do_not_add_up_block_the_record():
    # both readers agree on subtotal and tax, but an independent ledger says they sum to 120
    out = _decide(_receipt(["text", "image"], GOOD),
                  [{"kind": "sum", "quantities": ["subtotal", "tax"], "value": 120, "tolerance": 0, "source": "ledger"}])
    rec = out["record"]
    assert rec["trust"] == "check" and rec["checks"]["fail"] == 1
    assert any("do not add up" in r for r in rec["reasons"])


def test_one_holding_check_per_relation_is_enough():
    # a reader that misread the total sends a check with its own (wrong) total; another reader's check holds
    out = _decide(_receipt(["text", "image"], GOOD),
                  [{"kind": "sum", "quantities": ["subtotal", "tax"], "value": 110, "tolerance": 0, "source": "text"},
                   {"kind": "sum", "quantities": ["subtotal", "tax"], "value": 101, "tolerance": 0, "source": "ocr"}])
    assert out["record"]["checks"] == {"relations": 1, "hold": 1, "fail": 0, "unverifiable": 0}


def test_a_check_on_a_figure_with_no_pick_cannot_be_verified():
    out = _decide(_receipt(["text", "image"], {"subtotal": 100, "total": 110}),
                  [{"kind": "sum", "quantities": ["subtotal", "tax"], "value": 110, "tolerance": 0, "source": "text"}])
    rec = out["record"]
    assert rec["trust"] == "check" and rec["checks"]["unverifiable"] == 1


def test_every_response_has_a_record():
    out = _decide([{"quantity": "x", "value": 1, "source": "a"}])
    assert set(out["record"]) == {"trust", "reasons", "fields", "trusted_fields", "checks"}
