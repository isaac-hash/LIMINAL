"""Bounds in liminal/decide: a count of a wider group is a ceiling, applied by code by reliability (SUMMARY AO)."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from liminal_api import decide as D

ENGINES = {"decide": D.Engine(Path(__file__).resolve().parents[1] / "models/api/decide_liminal.pt")}
_d2 = Path(__file__).resolve().parents[1] / "models/api/decide2_liminal.pt"
if _d2.exists():
    ENGINES["decide-2"] = D.Engine(_d2, slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True)

# Laundry run, eval 2026-12-26: customers = working adults 22-35 on the Lagos mainland
CLAIMS = [{"quantity": "customers", "value": 1_620_000, "source": "analyst estimate", "source_type": "assumed"},
          {"quantity": "customers", "value": 25_000_000, "source": "a blog", "source_type": "blog"},
          {"quantity": "customers", "value": 25_000_000, "source": "another blog", "source_type": "blog"}]
LAGOS = {"quantity": "customers", "max": 13_491_804, "source": "Lagos population (UNFPA 2022)", "source_type": "official"}


@pytest.mark.parametrize("name", list(ENGINES))
def test_a_reliable_ceiling_excludes_what_breaks_it(name):
    d = ENGINES[name].decide(D.DecideRequest(claims=CLAIMS, bounds=[LAGOS]))["decisions"][0]
    assert d["value"] == 1_620_000
    assert [x["value"] for x in d["excluded"]] == [25_000_000, 25_000_000]
    assert all(x["by"] == "bound" and "ceiling" in x["reason"] for x in d["excluded"])
    assert d["bounds"][0]["max"] == 13_491_804


@pytest.mark.parametrize("name", list(ENGINES))
def test_without_the_bound_the_two_blogs_win(name):
    d = ENGINES[name].decide(D.DecideRequest(claims=CLAIMS))["decisions"][0]
    assert d["value"] == 25_000_000 and "excluded" not in d


@pytest.mark.parametrize("name", list(ENGINES))
def test_a_weaker_bound_only_warns(name):
    weak = {**LAGOS, "source_type": "blog", "source": "a forum"}
    claims = [{"quantity": "customers", "value": 20_000_000, "source": "NBS", "source_type": "official"},
              {"quantity": "customers", "value": 20_000_000, "source": "research", "source_type": "research"}]
    d = ENGINES[name].decide(D.DecideRequest(claims=claims, bounds=[weak]))["decisions"][0]
    assert d["value"] == 20_000_000 and d["excluded"] == [] and d["trust"] == "check"
    assert d["bound_warnings"] and "weaker source" in d["bound_warnings"][0]["reason"]


@pytest.mark.parametrize("name", list(ENGINES))
def test_every_claim_out_of_bounds_gives_no_value(name):
    floor = {"quantity": "customers", "min": 30_000_000, "source": "census", "source_type": "official"}
    d = ENGINES[name].decide(D.DecideRequest(claims=CLAIMS, bounds=[floor]))["decisions"][0]
    assert d["value"] is None and d["trust"] == "check" and d["decided_by"] == "scope and bounds"
    assert len(d["excluded"]) == 3


@pytest.mark.parametrize("name", list(ENGINES))
def test_bounds_keep_other_quantities_and_numbering(name):
    claims = [{"quantity": "other", "value": 5, "source_type": "official"}] + CLAIMS
    out = ENGINES[name].decide(D.DecideRequest(claims=claims, bounds=[LAGOS]))["decisions"]
    d = next(x for x in out if x["quantity"] == "customers")
    assert d["candidates"][0]["supported_by"][0]["claim"] == 1          # caller's numbering, not the filtered one
    assert next(x for x in out if x["quantity"] == "other")["value"] == 5


def test_a_bound_needs_a_side_and_tolerance_applies():
    with pytest.raises(ValidationError):
        D.Bound(quantity="q")
    b = D.Bound(quantity="q", max=100, tolerance=0.02)
    assert D.bound_breach(101.9, b) == "" and "ceiling" in D.bound_breach(103, b)
