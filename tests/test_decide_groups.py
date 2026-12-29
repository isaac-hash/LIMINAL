"""Claims that share a `group` (same model sampled again, copied reports) count once (SUMMARY BL)."""
import liminal_api.decide as D


def _engine():
    from pathlib import Path
    return D.Engine(Path(__file__).resolve().parents[1] / "models" / "api" / "decide_liminal.pt")


def test_copies_of_a_weak_source_do_not_outvote_a_strong_one():
    eng = _engine()
    strong = [{"quantity": "x", "value": 10, "source": "registry", "reliability": 0.85}]
    copies = [{"quantity": "x", "value": 12, "source": f"blog copy {i}", "reliability": 0.72} for i in range(4)]
    plain = eng.decide(D.DecideRequest(claims=strong + copies))["decisions"][0]
    grouped = eng.decide(D.DecideRequest(claims=strong + [dict(c, group="one report") for c in copies]))["decisions"][0]
    assert plain["value"] == 12                   # four 'independent' blogs outvote the registry
    assert grouped["value"] == 10                 # one report, copied four times, does not
    cand = next(c for c in grouped["candidates"] if c["value"] == 12)
    assert len(cand["supported_by"]) == 4         # every copy is still cited


def test_no_group_means_no_change():
    eng = _engine()
    cl = [{"quantity": "x", "value": v, "source": s, "reliability": r} for v, s, r in [(5, "a", 0.8), (5, "b", 0.7), (6, "c", 0.9)]]
    a = eng.decide(D.DecideRequest(claims=cl))["decisions"][0]
    b = eng.decide(D.DecideRequest(claims=[dict(c, group=c["source"]) for c in cl]))["decisions"][0]
    assert a["value"] == b["value"] and a["confidence"] == b["confidence"]
