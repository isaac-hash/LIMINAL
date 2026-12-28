"""/v1/memory: record cap, rate limit, billing, and the admin settings that change them on a running server."""
import json, os, sys, tempfile, threading

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from liminal_api import admin, app as A, billing as B, memory as MEM  # noqa: E402

C = TestClient(A.app)


@pytest.fixture(autouse=True)
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("LIMINAL_DB", str(tmp_path / "b.db")); monkeypatch.setenv("LIMINAL_BILLING", "1")
    monkeypatch.setenv("LIMINAL_API_KEYS", "own-key")
    for env, _, _ in B.SETTINGS.values():
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("LIMINAL_RPM_MEMORY", raising=False)
    A._limiter.buckets.clear()


def h(key):
    return {"Authorization": f"Bearer {key}"}


def record(key, n=1, ns="n"):
    return C.post("/v1/memory/record", headers=h(key), json={"records": [
        {"namespace": ns, "key": f"k{i}", "value": "v", "source": "tool"} for i in range(n)]})


def current(key, *keys, ns="n"):
    return C.post("/v1/memory/current", headers=h(key), json={"namespace": ns, "keys": list(keys)})


def run_admin(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["admin", *args]); admin.main()
    return capsys.readouterr().out


def test_cap_refuses_the_whole_batch_and_forgetting_frees_room():
    key = B.create_key("acme", 5); B.set_setting("memory-cap", "3")
    assert record(key, 2).status_code == 200
    r = record(key, 2)
    assert r.status_code == 409 and r.json()["error"]["type"] == "memory_full" and "2 of 3" in r.json()["error"]["message"]
    assert C.get("/v1/usage", headers=h(key)).json()["memory"]["records"] == 2       # none of the refused batch
    assert C.get("/v1/usage", headers=h(key)).json()["by_model"]["liminal/memory-record"]["requests"] == 1   # nor charged
    assert record(key, 1).status_code == 200                                          # exactly at the cap
    assert current(key, "k0").json()["facts"][0]["value"] == "v"                      # a full memory still answers
    assert C.delete("/v1/memory", params={"namespace": "n"}, headers=h(key)).json()["deleted"] == 3
    assert record(key, 3).status_code == 200


def test_admin_can_set_disable_and_reset_the_cap_for_one_key_or_all():
    a, b = B.create_key("a", 5), B.create_key("b", 5)
    B.set_setting("memory-cap", "1"); B.set_setting("memory-cap", "off", "a")
    assert record(a, 5).status_code == 200 and record(b, 5).status_code == 409
    B.set_setting("memory-cap", "off")
    assert record(b, 5).status_code == 200
    B.set_setting("memory-cap", "2"); B.reset_setting("memory-cap", "a")
    assert record(a).status_code == 409                                              # back to the server's value
    B.reset_setting("memory-cap")
    assert B.show_settings("a")["memory-cap"] == {"value": "100000", "from": "default"}


def test_cap_holds_under_concurrent_writers():
    key = B.create_key("busy", 5); B.set_setting("memory-cap", "10")
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(record(key, 3).status_code)) for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(codes) == [200] * 3 + [409] * 5 and A._mem().count(MEM.Memory.owner(key)) == 9


def test_memory_is_billed_per_record_and_per_fact():
    key = B.create_key("acme", 1)
    r = record(key, 10)
    assert float(r.headers["x-liminal-charged-usd"]) == pytest.approx(10 * 0.01 / 1000)
    r = current(key, "k0", "k1", "k2")
    assert float(r.headers["x-liminal-charged-usd"]) == pytest.approx(3 * 0.05 / 1000)
    u = C.get("/v1/usage", headers=h(key)).json()
    assert u["credit_remaining_usd"] == pytest.approx(1 - 0.0001 - 0.00015)
    assert {m: x["requests"] for m, x in u["by_model"].items()} == {"liminal/memory-record": 1, "liminal/memory-current": 1}
    assert C.get("/v1/memory/history", params={"namespace": "n", "key": "k0"}, headers=h(key)).status_code == 200
    assert C.delete("/v1/memory", params={"namespace": "n"}, headers=h(key)).status_code == 200
    assert C.get("/v1/usage", headers=h(key)).json()["credit_remaining_usd"] == u["credit_remaining_usd"]    # both free


def test_no_credit_stores_nothing_but_can_still_forget():
    key = B.create_key("broke", 0)
    assert record(key).status_code == 402 and record(key).json()["error"]["type"] == "insufficient_quota"
    assert current(key, "k0").status_code == 402
    assert A._mem().count(MEM.Memory.owner(key)) == 0
    assert C.delete("/v1/memory", params={"namespace": "n"}, headers=h(key)).status_code == 200


def test_admin_can_disable_billing_and_change_prices():
    free, paid = B.create_key("pilot", 0), B.create_key("acme", 1)
    B.set_setting("memory-billing", "off", "pilot")
    r = record(free)
    assert r.status_code == 200 and "x-liminal-charged-usd" not in r.headers and current(free, "k0").status_code == 200
    B.set_setting("memory-record-price", "2")
    assert float(record(paid).headers["x-liminal-charged-usd"]) == pytest.approx(0.002)
    B.set_setting("memory-billing", "off")
    assert "x-liminal-charged-usd" not in record(paid).headers


def test_operator_keys_are_not_capped_or_billed():
    B.set_setting("memory-cap", "1")
    r = record("own-key", 5, ns="own")
    assert r.status_code == 200 and "x-liminal-charged-usd" not in r.headers


def test_rate_limit_is_shared_by_the_memory_endpoints(monkeypatch):
    monkeypatch.setenv("LIMINAL_RPM_MEMORY", "2")
    key = B.create_key("fast", 1)
    assert record(key).status_code == 200 and current(key, "k0").headers["x-ratelimit-remaining-requests"] == "0"
    r = record(key)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert record(B.create_key("other", 1)).status_code == 200


def test_bad_settings_are_refused():
    B.create_key("acme", 1)
    for name, value in (("memory-cap", "0"), ("memory-cap", "-5"), ("memory-cap", "1.5"), ("memory-cap", ""), ("memory-billing", "maybe"),
                        ("memory-record-price", "nan"), ("memory-record-price", "-1"), ("memory-current-price", "inf"), ("nope", "1")):
        with pytest.raises(ValueError):
            B.set_setting(name, value)
    with pytest.raises(KeyError):
        B.set_setting("memory-cap", "5", "no-such-key")
    assert {x["from"] for x in B.show_settings().values()} == {"default"}


def test_admin_commands(monkeypatch, capsys):
    B.create_key("acme", 1)
    monkeypatch.setenv("LIMINAL_MEMORY_CAP", "700")
    assert json.loads(run_admin(monkeypatch, capsys, "settings"))["memory-cap"] == {"value": "700", "from": "environment"}
    run_admin(monkeypatch, capsys, "set", "memory-cap", "50")
    out = json.loads(run_admin(monkeypatch, capsys, "set", "memory-cap", "OFF", "--name", "acme"))
    assert out["memory-cap"] == {"value": "off", "from": "key"}
    out = json.loads(run_admin(monkeypatch, capsys, "reset", "memory-cap", "--name", "acme"))
    assert out["memory-cap"] == {"value": "50", "from": "server"}
    for bad in (("set", "memory-cap", "lots"), ("set", "memory-cap", "5", "--name", "nobody")):
        with pytest.raises(SystemExit):
            run_admin(monkeypatch, capsys, *bad)
