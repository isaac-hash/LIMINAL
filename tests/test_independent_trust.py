"""`min_independent`: `trust` only when enough independent sources back the pick (SUMMARY BR)."""
from pathlib import Path
import liminal_api.decide as D

_ENG = None


def _engine():
    global _ENG
    if _ENG is None:
        _ENG = D.Engine(Path(__file__).resolve().parents[1] / "models" / "api" / "decide_liminal.pt")
    return _ENG


def _one(claims, **kw):
    return _engine().decide(D.DecideRequest(claims=claims, **kw))["decisions"][0]


AGREE = [{"quantity": "x", "value": 10, "source": s, "reliability": 0.9} for s in ("a", "b", "c")]


def test_count_uses_group_then_source_then_claim():
    req = D.DecideRequest(claims=[
        {"quantity": "x", "value": 1, "source": "a", "group": "g"},
        {"quantity": "x", "value": 1, "source": "b", "group": "g"},      # same group as the first: counts once
        {"quantity": "x", "value": 1, "source": "a"},                    # no group: by source
        {"quantity": "x", "value": 1, "source": "a"},                    # same source again
        {"quantity": "x", "value": 1},                                   # neither: its own
        {"quantity": "x", "value": 1}])
    assert D.independent_sources(req, list(range(6))) == 4
    assert D.independent_sources(req, list(range(6)), stale=[False, False, True, True, False, False]) == 3


def test_default_keeps_the_old_behaviour():
    d = _one(AGREE, min_independent=1)
    assert d["trust"] == "trust" and not any("independent source" in r for r in d["reasons"])


def test_one_source_is_not_enough_when_two_are_required():
    single = [{"quantity": "x", "value": 10, "source": "registry", "reliability": 0.95}]
    assert _one(single, min_independent=1)["trust"] == "trust"
    d = _one(single, min_independent=2)
    assert d["trust"] == "check" and d["value"] == 10          # the pick is unchanged, only the label
    assert any("independent source" in r for r in d["reasons"])


def test_copies_in_one_group_count_once():
    grouped = [dict(c, group="same model") for c in AGREE]
    assert _one(AGREE, min_independent=2)["trust"] == "trust"
    assert _one(grouped, min_independent=2)["trust"] == "check"


def test_checks_are_not_counted_as_sources_by_default():
    # counting an independent check as a source added trusted errors on the receipts dev split (SUMMARY BR)
    claims = [{"quantity": "a", "value": 3, "source": "r1", "reliability": 0.95},
              {"quantity": "b", "value": 4, "source": "r1", "reliability": 0.95}]
    other = [{"kind": "sum", "quantities": ["a", "b"], "value": 7, "tolerance": 0, "source": "ledger", "reliability": 0.95}]

    def a(**kw):
        return next(d for d in _engine().decide(D.DecideRequest(claims=claims, checks=other, min_independent=2, **kw))["decisions"]
                    if d["quantity"] == "a")
    assert D.INDEPENDENT_CHECKS_COUNT is False
    assert any("independent source" in r for r in a()["reasons"])
    D.INDEPENDENT_CHECKS_COUNT = True
    try:
        assert not any("independent source" in r for r in a()["reasons"])
    finally:
        D.INDEPENDENT_CHECKS_COUNT = False


def test_uncalibrated_requests_need_two_independent_sources():
    single = [{"quantity": "x", "value": 10, "source": "registry", "reliability": 0.95}]
    out = _engine().decide(D.DecideRequest(claims=single))
    assert out["decisions"][0]["trust"] == "check" and out["calibration"]["calibrated"] is False
    assert out["calibration"]["min_independent"] == D.UNCALIBRATED_MIN_INDEPENDENT == 2
    cal = _engine().decide(D.DecideRequest(claims=single, temperature=1.0))
    assert cal["decisions"][0]["trust"] == "trust" and cal["calibration"]["calibrated"] is True
