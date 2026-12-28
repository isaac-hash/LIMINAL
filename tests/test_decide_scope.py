"""Scope filter in liminal/decide: claims that count something else are excluded and reported (SUMMARY AL)."""
from pathlib import Path

import pytest

from liminal_api import decide as D

ENGINES = {"decide": D.Engine(Path(__file__).resolve().parents[1] / "models/api/decide_liminal.pt")}
_d2 = Path(__file__).resolve().parents[1] / "models/api/decide2_liminal.pt"
if _d2.exists():
    ENGINES["decide-2"] = D.Engine(_d2, slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True)

MSME = [  # the Nigerian MSME count: the 2020 survey is the latest official count; older surveys are repeated widely
    (39654385, "guardian.ng (SMEDAN/NBS report)", "news", 2020), (39654385, "pwc.com MSME survey 2024", "research", 2020),
    (39700000, "ifc.org market bite", "international", 2020), (39654385, "brandspurng.com", "blog", None),
    (41500000, "smedan.gov.ng (2017 survey)", "official", 2017), (41543028, "vanguardngr.com (2017 survey)", "news", 2017),
    (41500000, "businessday.ng (2017 survey)", "news", 2017), (41000000, "statista.com (NBS 2017)", "research", 2017),
    (37000000, "vanguardngr.com (2013 survey)", "news", 2013)]


def msme_request(scoped):
    claims = [{"quantity": "msmes", "value": v, "source": s, "source_type": t, **({"scope": {"survey": y}} if y else {})}
              for v, s, t, y in MSME]
    q = {"id": "msmes", **({"scope": {"survey": 2020}} if scoped else {})}
    return D.DecideRequest(quantities=[q], claims=claims)


@pytest.mark.parametrize("name", list(ENGINES))
def test_scope_excludes_other_surveys_and_fixes_the_msme_count(name):
    d = ENGINES[name].decide(msme_request(True))["decisions"][0]
    assert 39_000_000 <= d["value"] <= 40_300_000
    assert {x["source"] for x in d["excluded"]} == {s for v, s, t, y in MSME if y in (2017, 2013)}
    assert all("survey is" in x["reason"] for x in d["excluded"])
    assert all(c["supported_by"][0]["claim"] in (0, 1, 2, 3) for c in d["candidates"])   # caller's claim numbering


@pytest.mark.parametrize("name", list(ENGINES))
def test_without_scope_nothing_changes(name):
    d = ENGINES[name].decide(msme_request(False))["decisions"][0]
    assert "excluded" not in d


def test_scope_rules():
    assert D.scope_match({"place": "Nigeria"}, {"place": "nigeria"})[0]
    assert not D.scope_match({"place": "Nigeria"}, {"place": "Lagos"})[0]
    assert D.scope_match({"year": {"min": 2020, "max": 2022}}, {"year": "2021"})[0]
    assert not D.scope_match({"year": {"min": 2020, "max": 2022}}, {"year": 2017})[0]
    assert D.scope_match({"counts": "micro enterprises"}, {"counts": "registered micro enterprises"})[0]
    assert D.scope_match({"unit": ["count", "businesses"]}, {"unit": "businesses"})[0]
    assert D.scope_match({"survey": 2020}, {})[0] and not D.scope_match({"survey": 2020}, {}, strict=True)[0]


def test_all_claims_out_of_scope_returns_check_with_reasons():
    req = D.DecideRequest(quantities=[{"id": "x", "scope": {"place": "Lagos"}}],
                          claims=[{"quantity": "x", "value": 5, "source_type": "official", "scope": {"place": "Abuja"}}])
    d = ENGINES["decide"].decide(req)["decisions"][0]
    assert d["value"] is None and d["trust"] == "check" and len(d["excluded"]) == 1


@pytest.mark.parametrize("want, other", [("አዲስ አበባ", "ሐዋሳ"), ("القاهرة", "الخرطوم"), ("ọkọ̀", "ọkọ́"), ("ƙasa", "ɗasa"),
                                         ("Ọ̀yọ́", "Ọ̀ṣun"), ("₦", "$"), ("₦ million", "$ million"), ("%", "‰")])
def test_scope_compares_every_script(want, other):
    import unicodedata as u
    assert not D.scope_match({"place": want}, {"place": other})[0]
    assert D.scope_match({"place": want}, {"place": want})[0]
    assert D.scope_match({"place": u.normalize("NFC", want)}, {"place": u.normalize("NFD", want)})[0]
    req = D.DecideRequest(quantities=[{"id": "q", "scope": {"place": want}}], claims=[
        {"quantity": "q", "value": 10, "source": "a", "source_type": "news", "scope": {"place": want}},
        {"quantity": "q", "value": 99, "source": "b", "source_type": "official", "scope": {"place": other}}])
    d = ENGINES["decide"].decide(req)["decisions"][0]
    assert d["value"] == 10 and len(d["excluded"]) == 1


def test_scope_words_and_keys_in_other_scripts():
    import unicodedata as u
    assert D.scope_match({"place": "አበባ"}, {"place": "አዲስ አበባ"})[0]              # word subset still works
    nfc, nfd = (u.normalize(x, "ìlú") for x in ("NFC", "NFD"))
    assert not D.scope_match({nfc: "Lagos"}, {nfd: "Kano"})[0]                    # a key in the other form is not "unstated"
