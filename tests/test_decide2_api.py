"""liminal/decide-2 served next to liminal/decide (SUMMARY AH): same results on ordinary requests, long chains solved."""
import json

import pytest
from fastapi.testclient import TestClient

import liminal_api.app as A

C = TestClient(A.app)
pytestmark = pytest.mark.skipif(A._decide2 is None, reason="models/api/decide2_liminal.pt not installed")


def chat(model, payload):
    r = C.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": json.dumps(payload)}]})
    assert r.status_code == 200, r.text
    return r.json()["liminal"]


def chain(H):
    vals = [500 + 37 * k for k in range(H + 1)]; delta = 90
    claims = [{"quantity": "q0", "value": vals[0], "source": f"official {i}", "reliability": 0.9} for i in range(3)]
    for k in range(1, H + 1):
        claims += [{"quantity": f"q{k}", "value": vals[k], "source": "a", "reliability": 0.59},
                   {"quantity": f"q{k}", "value": vals[k] + delta, "source": "b", "reliability": 0.59}]
    checks = [{"kind": "diff", "quantities": [f"q{k}", f"q{k + 1}"], "value": vals[k] - vals[k + 1], "tolerance": 0.0005,
               "source": "ledger", "reliability": 0.9} for k in range(H)]
    return {"quantities": [{"id": f"q{k}", "tolerance": 0.0005} for k in range(H + 1)], "claims": claims, "checks": checks}, vals


ORDINARY = {"quantities": [{"id": "cement_ngn"}, {"id": "rods_ngn"}],
            "claims": [{"quantity": "cement_ngn", "value": 1250000, "source": "invoice", "source_type": "invoice"},
                       {"quantity": "cement_ngn", "value": 1520000, "source": "delivery note", "source_type": "company"},
                       {"quantity": "rods_ngn", "value": 2300000, "source": "invoice", "source_type": "invoice"},
                       {"quantity": "rods_ngn", "value": 2030000, "source": "delivery note", "source_type": "company"}],
            "checks": [{"kind": "sum", "quantities": ["cement_ngn", "rods_ngn"], "value": 3550000, "source": "PO total",
                        "source_type": "filing"}]}


def test_listed_and_aliases():
    ids = [m["id"] for m in C.get("/v1/models").json()["data"]]
    assert "liminal/decide-2" in ids
    for m in ("liminal/decide", "liminal/decide-1", "liminal/decide-2"):
        assert chat(m, ORDINARY)["model"] == m


def test_same_answers_on_an_ordinary_request():
    """Same values. decide-2 is a little more cautious: here the PO total fits both readings, the honest confidence is
    about 0.88 and decide-2 says 0.76 (check) where decide says 0.94 (trust). On the 150 AP orders it labels trust on
    86.1% of figures vs 87.7%, with the same 4 trust errors."""
    a, b = chat("liminal/decide", ORDINARY), chat("liminal/decide-2", ORDINARY)
    assert [d["value"] for d in a["decisions"]] == [d["value"] for d in b["decisions"]]


def test_long_chain_beyond_the_first_model():
    req, vals = chain(20)                     # 21 linked figures: one chunk for decide-2, split for decide
    out = {d["quantity"]: d for d in chat("liminal/decide-2", req)["decisions"]}
    assert all(out[f"q{k}"]["value"] == vals[k] for k in range(21))
    assert out["q20"]["steps"] == 60
