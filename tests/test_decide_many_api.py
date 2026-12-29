"""liminal/decide-many (SUMMARY BI/BJ): served beside liminal/decide; many reports per figure; per-request temperature."""
import json

import pytest
from fastapi.testclient import TestClient

import liminal_api.app as A

C = TestClient(A.app)
pytestmark = pytest.mark.skipif(A._decide_many_pool is None, reason="liminal/decide-many is off (LIMINAL_ENABLE_DECIDE_MANY=0) or not installed")


def chat(model, payload):
    r = C.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": json.dumps(payload)}]})
    assert r.status_code == 200, r.text
    return r.json()["liminal"]


def test_listed_and_integrity_checked():
    assert any(m["id"] == "liminal/decide-many" for m in C.get("/v1/models").json()["data"])
    assert A.MODEL_STATUS["decide-many"] == "ok"


def test_many_agents_one_answer():
    # 7 agents: four mid-reliability agents agree on 42, three weaker agents split; the majority answer wins and is trusted
    claims = [{"quantity": "answer", "value": 42, "source": f"agent{i}", "reliability": 0.8} for i in range(4)]
    claims += [{"quantity": "answer", "value": v, "source": f"weak{i}", "reliability": 0.55} for i, v in enumerate([40, 44, 41])]
    d = chat("liminal/decide-many", {"claims": claims})["decisions"][0]
    assert d["value"] == 42 and d["trust"] == "trust"


def test_one_strong_source_beats_many_weak_wrong_ones():
    claims = [{"quantity": "x", "value": 7, "source": "registry", "reliability": 0.97}]
    claims += [{"quantity": "x", "value": 9, "source": f"blog{i}", "reliability": 0.35} for i in range(3)]
    assert chat("liminal/decide-many", {"claims": claims})["decisions"][0]["value"] == 7


def test_temperature_moves_confidence_not_pick():
    claims = [{"quantity": "x", "value": 1, "source": "a", "reliability": 0.8}, {"quantity": "x", "value": 1, "source": "b", "reliability": 0.7},
              {"quantity": "x", "value": 2, "source": "c", "reliability": 0.7}]
    lo = chat("liminal/decide-many", {"claims": claims, "temperature": 0.5})["decisions"][0]
    hi = chat("liminal/decide-many", {"claims": claims, "temperature": 4.0})["decisions"][0]
    assert lo["value"] == hi["value"] == 1 and lo["confidence"] > hi["confidence"]
    one = chat("liminal/decide", {"claims": claims, "temperature": 4.0})["decisions"][0]
    assert one["confidence"] < chat("liminal/decide", {"claims": claims})["decisions"][0]["confidence"]


def test_temperature_out_of_range_is_refused():
    r = C.post("/v1/chat/completions", json={"model": "liminal/decide-many", "messages": [{"role": "user", "content": json.dumps(
        {"claims": [{"quantity": "x", "value": 1, "source": "a", "reliability": 0.8}], "temperature": 50})}]})
    assert r.status_code in (400, 422)
