"""Edge cases over HTTP: bad input gets a clear 4xx, legal-but-odd input gets warnings, nothing returns 5xx (SUMMARY AP)."""
import json
import threading

import pytest
from fastapi.testclient import TestClient

from liminal_api.app import app

C = TestClient(app, raise_server_exceptions=False)
MODELS = ["liminal/decide", "liminal/decide-2"]


def Q(v, s="official", q="x"):
    return {"quantity": q, "value": v, "source_type": s}


def post(payload, model="liminal/decide", raw=None):
    body = raw if raw is not None else json.dumps(
        {"model": model, "messages": [{"role": "user", "content": json.dumps(payload, allow_nan=True)}]}, allow_nan=True)
    return C.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})


REJECT = {  # payload -> words the error must contain
    "nan": ({"claims": [Q(float("nan")), Q(5)]}, "finite"),
    "inf": ({"claims": [Q(float("inf"))]}, "finite"),
    "too large": ({"claims": [Q(1e30)]}, "at most"),
    "nan check": ({"claims": [Q(1), Q(2, q="y")], "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": float("nan")}]}, "finite"),
    "min above max": ({"claims": [Q(5)], "bounds": [{"quantity": "x", "min": 10, "max": 1}]}, "above max"),
    "bound without side": ({"claims": [Q(5)], "bounds": [{"quantity": "x"}]}, "max or min"),
    "duplicate ids": ({"quantities": [{"id": "x"}, {"id": "x"}], "claims": [Q(1)]}, "unique"),
    "no claims": ({"claims": []}, "at least 1"),
    "comma number": ({"claims": [{**Q(1), "value": "1,200"}]}, "valid number"),
}


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("case", list(REJECT))
def test_bad_input_is_a_clear_422(case, model):
    payload, words = REJECT[case]
    r = post(payload, model)
    assert r.status_code == 422 and words in r.json()["error"]["message"], r.text


@pytest.mark.parametrize("raw,status,words", [
    ("[1,2]", 400, "JSON object"), ("hello", 400, "must be JSON"),
    (json.dumps({"model": "liminal/decide"}), 400, "'messages'"),
    (json.dumps({"model": "liminal/decide", "messages": "hi"}), 400, "'messages'"),
    (json.dumps({"model": "liminal/decide", "messages": [{"role": "user", "content": "[1,2]"}]}), 400, "must be JSON"),
    (json.dumps({"model": "liminal/decide", "messages": ["not an object"]}), 400, "must be JSON"),
    (json.dumps({"model": "nope", "messages": [{"role": "user", "content": "{}"}]}), 404, "unknown model"),
])
def test_bad_envelope_is_a_clear_4xx(raw, status, words):
    r = post(None, raw=raw)
    assert r.status_code == status and words in r.json()["error"]["message"], r.text


WARN = {
    "undeclared": ({"quantities": [{"id": "x"}], "claims": [Q(1), Q(2, q="y")]}, "not in 'quantities'"),
    "declared without claims": ({"quantities": [{"id": "x"}, {"id": "z"}], "claims": [Q(1)]}, "no claims, so no decision"),
    "check on missing": ({"claims": [Q(1), Q(2, q="y")], "checks": [{"kind": "sum", "quantities": ["x", "z"], "value": 3}]}, "cannot constrain"),
    "bound on missing": ({"claims": [Q(5)], "bounds": [{"quantity": "zz", "max": 1}]}, "has no claims"),
    "typo field": ({"claims": [{"quantity": "x", "value": 1, "soruce_type": "official"}]}, "claims[0].soruce_type"),
    "diff of three": ({"claims": [Q(1), Q(2, q="y"), Q(3, q="z")], "checks": [{"kind": "diff", "quantities": ["x", "y", "z"], "value": 1}]}, "first two"),
}


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("case", list(WARN))
def test_odd_input_is_decided_with_a_warning(case, model):
    payload, words = WARN[case]
    r = post(payload, model)
    assert r.status_code == 200
    assert any(words in w for w in r.json()["liminal"].get("warnings", [])), r.json()["liminal"].get("warnings")


def test_a_chain_longer_than_tested_warns_on_decide1_not_decide2():
    deep = {"claims": [Q(1.0, "news", q=f"c{i}") for i in range(21)],
            "checks": [{"kind": "diff", "quantities": [f"c{i+1}", f"c{i}"], "value": 0} for i in range(20)]}
    w1 = post(deep, "liminal/decide-1").json()["liminal"].get("warnings", [])
    w2 = post(deep, "liminal/decide-2").json()["liminal"].get("warnings", [])
    w3 = post(deep, "liminal/decide").json()["liminal"].get("warnings", [])   # the combined model since SUMMARY BO
    assert any("longer than this model is tested on (8)" in w for w in w1) and not w2 and not w3


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("payload", [
    {"claims": [Q(0), Q(0, "news"), Q(3, "blog")]}, {"claims": [Q(-5), Q(-5, "news"), Q(5, "blog")]},
    {"claims": [Q(1e18), Q(1e18, "news")], "checks": [{"kind": "product", "quantities": ["x", "y"], "value": 1e18}]},
    {"claims": [Q(1e-12), Q(1.01e-12, "news")]}, {"claims": [Q(float(i), "news") for i in range(1, 300)]},
    {"claims": [Q(float(i % 3 + 1), "news", q=f"q{i % 50}") for i in range(2000)]},
    {"quantities": [{"id": "x", "prefer_recent": True}], "claims": [{**Q(1), "as_of": "yesterday"}, {**Q(2), "as_of": "2024-13"}]},
    {"quantities": [{"id": "x", "scope": {"p": {"a": [1, {"b": 2}]}}}], "claims": [{**Q(1), "scope": {"p": [1, 2]}}]},
    {"claims": [Q(50), Q(2, q="y")], "bounds": [{"quantity": "x", "max": 10}], "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": 52}]},
])
def test_odd_but_legal_input_never_fails(payload, model):
    r = post(payload, model)
    assert r.status_code == 200, r.text
    assert "NaN" not in r.text and "Infinity" not in r.text


def test_concurrent_requests_match_serial_and_health_answers():
    small = lambda v: {"claims": [Q(v), Q(v * 2, "blog")]}  # noqa: E731
    serial = [post(small(v), "liminal/decide-2").json()["liminal"]["decisions"][0]["value"] for v in range(1, 13)]
    out = [None] * 12
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(
        i, post(small(i + 1), "liminal/decide-2").json()["liminal"]["decisions"][0]["value"])) for i in range(12)]
    [t.start() for t in ts]
    assert C.get("/health").status_code == 200
    [t.join() for t in ts]
    assert out == serial
