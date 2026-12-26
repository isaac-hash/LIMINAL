"""Production behaviour: readiness, model integrity, request ids, body limit, error codes (SUMMARY AP)."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from liminal_api import app as A

C = TestClient(A.app, raise_server_exceptions=False)
OK = {"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(
    {"claims": [{"quantity": "x", "value": 1, "source_type": "official"}]})}]}


def test_ready_reports_verified_models():
    r = C.get("/ready")
    assert r.status_code == 200 and r.json()["model_files"]["decide"] == "ok" and r.json()["decide-2"] is True


def test_every_reply_has_a_request_id_and_one_log_line(caplog):
    caplog.set_level(logging.INFO, logger="liminal_api")
    r = C.post("/v1/chat/completions", json=OK, headers={"x-request-id": "abc123", "authorization": "Bearer secret"})
    assert r.status_code == 200 and r.headers["x-request-id"] == "abc123"
    line = json.loads([m for m in caplog.messages if '"rid": "abc123"' in m][-1])
    assert line["status"] == 200 and line["model"] == "liminal/decide" and line["key"] and "secret" not in json.dumps(line)
    assert C.get("/health").headers["x-request-id"]


def test_a_body_over_the_limit_is_413(monkeypatch):
    monkeypatch.setattr(A, "MAX_BODY", 1000)
    r = C.post("/v1/chat/completions", content=json.dumps(OK) + " " * 2000, headers={"content-type": "application/json"})
    assert r.status_code == 413 and "larger than" in r.json()["error"]["message"]


def test_an_engine_bug_is_500_with_a_request_id_not_a_trace(monkeypatch):
    def boom(eng, req):
        raise KeyError("secret internal detail")
    monkeypatch.setattr(A, "_run_decide", boom)
    r = C.post("/v1/chat/completions", json=OK)
    assert r.status_code == 500 and r.headers["x-request-id"] in r.json()["error"]["message"]
    assert "secret internal detail" not in r.text


def test_a_changed_model_file_stops_the_server(tmp_path, monkeypatch):
    (tmp_path / "m.pt").write_bytes(b"weights")
    (tmp_path / "manifest.json").write_text(json.dumps({"decide": {"file": "m.pt", "sha256": "0" * 64}}))
    monkeypatch.setattr(A, "MODELS", tmp_path)
    monkeypatch.delenv("LIMINAL_SKIP_INTEGRITY", raising=False)
    with pytest.raises(RuntimeError, match="do not match"):
        A._verify_models()
    import hashlib
    (tmp_path / "manifest.json").write_text(json.dumps({"decide": {"file": "m.pt", "sha256": hashlib.sha256(b"weights").hexdigest()}}))
    assert A._verify_models() == {"decide": "ok"}
