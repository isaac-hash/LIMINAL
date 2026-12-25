"""Adaptive reasoning steps and the tie-aware vote fallback in liminal/decide (SUMMARY AF)."""
from pathlib import Path

from liminal_api import decide as D

ENG = D.Engine(Path(__file__).resolve().parents[1] / "models/api/decide_liminal.pt")


def chain(H):
    """q0 settled by official sources; q1..qH each with equally strong true and decoy reports; difference checks."""
    vals = [500 + 37 * k for k in range(H + 1)]; delta = 90
    claims = [{"quantity": "q0", "value": vals[0], "source": f"official {i}", "reliability": 0.9} for i in range(3)]
    for k in range(1, H + 1):
        claims += [{"quantity": f"q{k}", "value": vals[k], "source": "a", "reliability": 0.59},
                   {"quantity": f"q{k}", "value": vals[k] + delta, "source": "b", "reliability": 0.59}]
    checks = [{"kind": "diff", "quantities": [f"q{k}", f"q{k + 1}"], "value": vals[k] - vals[k + 1], "tolerance": 0.0005,
               "source": "ledger", "reliability": 0.9} for k in range(H)]
    req = D.DecideRequest(quantities=[{"id": f"q{k}", "tolerance": 0.0005} for k in range(H + 1)], claims=claims, checks=checks)
    return req, vals


def test_steps_follow_chain_depth():
    req, _ = chain(6)
    assert D.chain_depth(req, [f"q{k}" for k in range(7)]) == 6
    assert D.steps_for(req, [f"q{k}" for k in range(7)]) == 48
    single = D.DecideRequest(claims=[{"quantity": "x", "value": 1, "source_type": "official"}])
    assert D.steps_for(single, ["x"]) == D.STEPS_BASE


def test_deep_chain_far_end_is_carried_by_the_checks():
    req, vals = chain(6)
    out = {d["quantity"]: d for d in ENG.decide(req)["decisions"]}
    assert out["q6"]["value"] == vals[6] and out["q6"]["steps"] == 48
    assert out["q6"]["decided_by"] == "liminal"      # a tied vote no longer overrides the model


def test_shallow_requests_keep_twelve_steps():
    req = D.DecideRequest(claims=[{"quantity": "a", "value": 10, "source_type": "official"},
                                  {"quantity": "a", "value": 12, "source_type": "blog"}])
    assert ENG.decide(req)["decisions"][0]["steps"] == 12
