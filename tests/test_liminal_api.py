"""LIMINAL API tests (no network: the documents model uses a fake upstream).

    python -m pytest tests/test_liminal_api.py -q
"""
import json

import pytest
from fastapi.testclient import TestClient

import liminal_api.app as A
from liminal_api import documents as DOC

C = TestClient(A.app)
DECIDE = {"claims": [
    {"quantity": "smes", "value": 3329156, "source": "SMEDAN/NBS 2021", "source_type": "official", "evidence_id": "E3.1"},
    {"quantity": "smes", "value": 3300000, "source": "BusinessDay", "source_type": "news"},
    {"quantity": "smes", "value": 11000000, "source": "a blog", "source_type": "blog"},
    {"quantity": "a", "value": 40, "source_type": "blog"}, {"quantity": "a", "value": 55, "source_type": "blog"},
    {"quantity": "b", "value": 20, "source_type": "official"}],
    "checks": [{"kind": "sum", "quantities": ["a", "b"], "value": 75, "source_type": "official"}]}


def chat(model, content, **kw):
    return C.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": content}], **kw})


def test_health_and_models():
    assert C.get("/health").json()["ok"]
    ids = [m["id"] for m in C.get("/v1/models").json()["data"]]
    assert ids == ["liminal/decide", "liminal/decide-2"] + (["liminal/decide-many"] if A._decide_many_pool else []) + ["liminal/documents"]


def test_auth(monkeypatch):
    monkeypatch.setenv("LIMINAL_API_KEYS", "k1,k2")
    assert C.get("/v1/models").status_code == 401
    assert C.get("/v1/models", headers={"Authorization": "Bearer k2"}).status_code == 200
    assert chat("liminal/decide", json.dumps(DECIDE)).status_code == 401


def test_decide_openai_shape_and_choices():
    r = chat("liminal/decide", json.dumps(DECIDE))
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion" and body["choices"][0]["finish_reason"] == "stop"
    dec = {d["quantity"]: d for d in json.loads(body["choices"][0]["message"]["content"])["decisions"]}
    assert dec["smes"]["value"] == 3329156 and dec["smes"]["trust"] == "trust"
    assert dec["a"]["value"] == 55          # the official cross-check a + b = 75 settles two blog figures
    cited = [s["evidence_id"] for c in dec["smes"]["candidates"] for s in c["supported_by"]]
    assert "E3.1" in cited                  # audit trail keeps evidence ids
    assert body["liminal"]["decisions"] and body["usage"]["total_tokens"] > 0


def test_decide_fenced_json_and_content_parts():
    fenced = "Please decide:\n```json\n" + json.dumps(DECIDE) + "\n```"
    assert chat("liminal/decide", fenced).status_code == 200
    parts = [{"type": "text", "text": json.dumps(DECIDE)}]
    assert chat("liminal/decide", parts).status_code == 200


def test_close_call_falls_back_to_vote():
    req = {"claims": [{"quantity": "price", "value": v, "source_type": "marketplace"} for v in (450000, 455000, 120000)]}
    d = json.loads(chat("liminal/decide", json.dumps(req)).json()["choices"][0]["message"]["content"])["decisions"][0]
    assert d["value"] == 450000 and d["trust"] == "check"


def test_errors():
    assert chat("liminal/nope", "{}").status_code == 404
    assert chat("liminal/decide", "not json").status_code == 400
    assert chat("liminal/decide", json.dumps({"claims": []})).status_code == 422


def test_stream():
    r = chat("liminal/decide", json.dumps(DECIDE), stream=True)
    lines = [l for l in r.text.splitlines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert json.loads(lines[0][6:])["choices"][0]["delta"]["content"]


class FakeUp:
    """Reads 'ANSWER=x ABOUT=y' out of each document; answers 'Mahesh Bhatt' when asked about all documents."""
    def chat(self, messages, json_mode=False, reasoning=None, max_tokens=0):
        text = messages[-1]["content"]
        if json_mode:
            doc = text.split("Document:", 1)[1]
            a = doc.split("ANSWER=", 1)[1].split()[0] if "ANSWER=" in doc else "unknown"
            return json.dumps({"answer": a.replace("_", " "), "entity": "Lahu Ke Do Rang, 1979 film"}), {"prompt_tokens": 10, "completion_tokens": 5, "cost": 1e-5}
        return "Reasoning...\nALL CORRECT ANSWERS: [Mahesh Bhatt]", {"prompt_tokens": 50, "completion_tokens": 20, "cost": 5e-5}


@pytest.fixture
def fake_documents(monkeypatch):
    monkeypatch.setattr(A, "_documents", DOC.Engine(A.MODELS / "documents_liminal.pt", upstream=FakeUp()))


DOCS = {"question": "Who directed Lahu Ke Do Rang?", "documents": [
    "Lahu Ke Do Rang (1979) is a Hindi film directed by Mahesh Bhatt. ANSWER=Mahesh_Bhatt",
    "The 1979 film Lahu Ke Do Rang was directed by Mahesh Bhatt and stars Vinod Khanna. ANSWER=Mahesh_Bhatt",
    "Lahu Ke Do Rang (1979) is a Hindi film directed by Raj Kapoor. ANSWER=Raj_Kapoor",
    "Mumbai is a city in India."]}


def test_documents(fake_documents):
    body = chat("liminal/documents", json.dumps(DOCS)).json()
    res = body["liminal"]
    assert res["candidates"] and len(res["per_document"]) == 4
    assert res["usage"]["cost"] > 0 and body["usage"]["upstream_cost_usd"] > 0
    assert body["choices"][0]["message"]["content"].split("\n")[0]


def test_documents_verify_and_plain_text(fake_documents):
    plain = "Question: Who directed Lahu Ke Do Rang?\n" + "\n".join(f"Document {i+1}: {d}" for i, d in enumerate(DOCS["documents"]))
    body = chat("liminal/documents", plain, response_format={"type": "json_object"}).json()
    assert set(json.loads(body["choices"][0]["message"]["content"])) == {"answers", "trust"}
    v = chat("liminal/documents", json.dumps({**DOCS, "verify": True})).json()["liminal"]
    assert v["verified"] and v["llm_alone_answers"] == ["Mahesh Bhatt"] and v["trust"] in ("trust", "check")


def test_default_limits_and_both_decide_models_share_one(monkeypatch):
    for name in ("DECIDE", "DOCUMENTS", "MEMORY"):
        monkeypatch.delenv(f"LIMINAL_RPM_{name}", raising=False)
    lim = A.RateLimiter()
    assert [lim.rpm(m) for m in ("liminal/decide", "liminal/decide-2", "liminal/documents", A.MEMORY, "other")] == [180, 180, 60, 180, 0]
    monkeypatch.setenv("LIMINAL_RPM_DECIDE", "2")
    assert [lim.take("k", m)[0] for m in ("liminal/decide", "liminal/decide-2", "liminal/decide-1", "liminal/documents", A.MEMORY)] \
        == [True, True, False, True, True]


def test_rate_limit_per_key_and_model(monkeypatch):
    monkeypatch.setenv("LIMINAL_API_KEYS", "k1,k2")
    monkeypatch.setenv("LIMINAL_RPM_DECIDE", "3")
    A._limiter.buckets.clear()
    h1, h2 = {"Authorization": "Bearer k1"}, {"Authorization": "Bearer k2"}
    body = {"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(DECIDE)}]}
    codes = [C.post("/v1/chat/completions", json=body, headers=h1).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = C.post("/v1/chat/completions", json=body, headers=h1)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert r.json()["error"]["type"] == "rate_limit_error"
    ok = C.post("/v1/chat/completions", json=body, headers=h2)  # another key has its own bucket
    assert ok.status_code == 200 and ok.headers["x-ratelimit-limit-requests"] == "3"
    monkeypatch.setenv("LIMINAL_RPM_DECIDE", "0")  # 0 = no limit
    assert C.post("/v1/chat/completions", json=body, headers=h1).status_code == 200
    A._limiter.buckets.clear()


@pytest.fixture
def billing(monkeypatch, tmp_path):
    from liminal_api import billing as B
    monkeypatch.setenv("LIMINAL_DB", str(tmp_path / "b.db"))
    monkeypatch.setenv("LIMINAL_BILLING", "1")
    monkeypatch.setenv("LIMINAL_API_KEYS", "admin-key")
    A._limiter.buckets.clear()
    return B


def test_billing_prepaid_decide_and_402(billing):
    B = billing
    key = B.create_key("acme", 0.00025)  # 2.5 decide calls at $0.10 per 1,000
    h = {"Authorization": f"Bearer {key}"}
    body = {"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(DECIDE)}]}
    r = C.post("/v1/chat/completions", json=body, headers=h)
    assert r.status_code == 200 and r.json()["usage"]["charged_usd"] == 0.0001
    assert float(r.headers["x-liminal-credit-remaining-usd"]) == pytest.approx(0.00015)
    assert C.post("/v1/chat/completions", json=body, headers=h).status_code == 200
    r = C.post("/v1/chat/completions", json=body, headers=h)
    assert r.status_code == 402 and r.json()["error"]["type"] == "insufficient_quota"
    u = C.get("/v1/usage", headers=h).json()
    assert u["metered"] and u["by_model"]["liminal/decide"]["requests"] == 2
    assert u["credit_remaining_usd"] == pytest.approx(0.00005)
    # unknown and disabled keys are refused; env keys stay unmetered
    assert C.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    B.set_active("acme", False)
    assert C.post("/v1/chat/completions", json=body, headers=h).status_code == 401
    r = C.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer admin-key"})
    assert r.status_code == 200 and "charged_usd" not in r.json()["usage"]


def test_billing_documents_no_upstream_call_without_credit(billing, fake_documents, monkeypatch):
    B = billing
    calls = []
    real = A._documents.answer
    monkeypatch.setattr(A._documents, "answer", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    key = B.create_key("poor", 0.0001)  # 4 documents cost $0.0004
    h = {"Authorization": f"Bearer {key}"}
    r = C.post("/v1/chat/completions", json={"model": "liminal/documents", "messages": [{"role": "user", "content": json.dumps(DOCS)}]}, headers=h)
    assert r.status_code == 402 and not calls  # refused before anything was spent
    B.top_up("poor", 1.0)
    r = C.post("/v1/chat/completions", json={"model": "liminal/documents", "messages": [{"role": "user", "content": json.dumps(DOCS)}]}, headers=h)
    assert r.status_code == 200 and calls
    assert r.json()["usage"]["charged_usd"] == pytest.approx(0.0004)  # 4 docs x $0.10/1k (above upstream x 1.5)
    adm = B.admin_usage("poor")["by_model"]["liminal/documents"]
    assert adm["documents"] == 4 and adm["margin_usd"] > 0


def test_byok_reads_on_the_callers_key_and_charges_less(billing, fake_documents, monkeypatch):
    B = billing
    seen = {}

    class ByokUp(FakeUp):
        def __init__(self, key=None, base=None, model=None):
            seen.update(key=key, base=base, model=model)
    monkeypatch.setattr(DOC, "Upstream", ByokUp)
    key = B.create_key("byok", 1.0)
    r = C.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "X-Upstream-Key": "sk-or-theirs",
                                                "X-Upstream-Model": "meta-llama/llama-3.1-8b-instruct"},
               json={"model": "liminal/documents", "messages": [{"role": "user", "content": json.dumps(DOCS)}]})
    assert r.status_code == 200 and seen == {"key": "sk-or-theirs", "base": None, "model": "meta-llama/llama-3.1-8b-instruct"}
    u = r.json()["usage"]
    assert u["upstream_billed_to"] == "caller" and u["charged_usd"] == pytest.approx(0.00012)  # 4 x $0.03/1k


def test_public_listing_has_no_web_app_routes():
    paths = C.get("/openapi.json").json()["paths"]
    assert "/v1/chat/completions" in paths
    assert not [p for p in paths if p.startswith(("/v1/admin", "/v1/account", "/v1/auth", "/v1/demo"))]
