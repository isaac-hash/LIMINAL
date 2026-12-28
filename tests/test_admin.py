"""The admin role and page endpoints: who gets in, what each change does, and that every change is logged."""
import json, os, tempfile

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from liminal_api import account_routes as AR, accounts as ACC, admin as CLI, app as A, billing as B  # noqa: E402

APP, BOSS, TEMP, PW = {"X-Liminal-App": "1"}, "boss@b.co", "temporary pass 1", "correct horse battery"


@pytest.fixture(autouse=True)
def server(monkeypatch, tmp_path):
    for k, v in {"LIMINAL_DB": str(tmp_path / "b.db"), "LIMINAL_BILLING": "1", "LIMINAL_SIGNUP": "1", "LIMINAL_API_KEYS": "own",
                 "LIMINAL_ADMIN_EMAIL": f" {BOSS.upper()} ", "LIMINAL_ADMIN_PASSWORD": TEMP}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ACC, "_N", 2 ** 8)
    AR.by_ip.seen.clear(); AR.by_login.seen.clear(); A._limiter.buckets.clear()


def client():
    return TestClient(A.app, base_url="http://localhost", headers=APP)


def login(email, password):
    c = client(); r = c.post("/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return c


@pytest.fixture
def boss():
    ACC.set_up_admins()
    c = login(BOSS, TEMP)
    assert c.post("/v1/auth/password", json={"password": PW}).status_code == 200
    return c


def log(c):
    return [(x["who"], x["action"], x["target"], x["old"], x["new"]) for x in c.get("/v1/admin/changes").json()["changes"]]


GETS = ("/v1/admin/overview", "/v1/admin/quality", "/v1/admin/settings", "/v1/admin/keys", "/v1/admin/accounts", "/v1/admin/changes",
        "/v1/admin/credit-requests")
CHANGES = (("put", "/v1/admin/settings/memory-cap", {"value": "5"}), ("delete", "/v1/admin/settings/memory-cap", None),
           ("post", "/v1/admin/keys", {"name": "x"}), ("post", "/v1/admin/keys/top-up", {"name": "x", "amount": 1}),
           ("post", "/v1/admin/keys/active", {"name": "x", "active": False}), ("post", "/v1/admin/accounts", {"email": "n@b.co"}),
           ("post", "/v1/admin/accounts/top-up", {"email": "u@b.co", "amount": 1}), ("post", "/v1/admin/quality/run", {"suite": "decide"}),
           ("post", "/v1/admin/keys/country", {"name": "x", "country": "NG"}), ("post", "/v1/admin/accounts/country", {"email": "u@b.co", "country": "NG"}),
           ("post", "/v1/admin/credit-requests/dismiss", {"email": "u@b.co"}))


def test_every_admin_route_is_covered_here():
    def paths(routes):
        for r in routes:
            if hasattr(r, "path") and r.path.startswith("/v1/admin"):
                yield from ((m.lower(), r.path) for m in r.methods)
    from liminal_api import admin_routes
    want = {("get", p) for p in GETS} | {(m, p.replace("memory-cap", "{name}")) for m, p, _ in CHANGES}
    assert set(paths(admin_routes.router.routes)) == want


def test_only_admins_get_in(boss):
    ACC.create_account("u@b.co", PW)
    user, nobody = login("u@b.co", PW), client()
    calls = [("get", p, None) for p in GETS] + list(CHANGES)
    for m, p, body in calls:
        kw = {"json": body} if body else {}
        assert user.request(m, p, **kw).status_code == 404 and nobody.request(m, p, **kw).status_code == 401, p
        assert client().request(m, p, headers={"Authorization": "Bearer own"}, **kw).status_code == 401, p     # a key is no admin
    for m, p, body in CHANGES:                                                                               # cross-site form
        assert boss.request(m, p, headers={"X-Liminal-App": ""}, **({"json": body} if body else {})).status_code == 403, p
    assert log(boss) == [("server start", "create account", BOSS, None, "$0 credit")]
    assert user.get("/v1/auth/session").json()["admin"] is False and boss.get("/v1/auth/session").json()["admin"] is True


def test_the_environment_alone_decides(boss, monkeypatch):
    assert boss.get("/v1/admin/keys").status_code == 200
    monkeypatch.setenv("LIMINAL_ADMIN_EMAIL", "other@b.co")
    assert boss.get("/v1/admin/keys").status_code == 404                    # at once, in a session that is already open
    monkeypatch.delenv("LIMINAL_ADMIN_EMAIL")
    assert boss.get("/v1/admin/keys").status_code == 404


def test_a_temporary_password_opens_nothing_until_it_is_replaced():
    ACC.set_up_admins(); c = login(BOSS, TEMP)
    assert c.get("/v1/auth/session").json()["must_change_password"] is True
    assert [c.get(p).status_code for p in ("/v1/admin/keys", "/v1/account/keys", "/v1/usage")] == [403, 403, 401]
    assert c.post("/v1/auth/password", json={"password": TEMP}).status_code == 400
    assert c.post("/v1/auth/password", json={"password": "short"}).status_code == 400
    other = login(BOSS, TEMP)
    assert c.post("/v1/auth/password", json={"password": PW}).status_code == 200
    assert c.get("/v1/admin/keys").status_code == 200 and other.get("/v1/admin/keys").status_code == 401     # others signed out
    assert c.post("/v1/auth/password", json={"password": "yet another one"}).status_code == 403              # once only
    assert ACC.authenticate(BOSS, TEMP) is None and ACC.authenticate(BOSS, PW)


def test_start_up_rules(monkeypatch, caplog):
    with TestClient(A.app):
        pass
    assert ACC.authenticate(BOSS, TEMP) and "admin_created" in caplog.text and TEMP not in caplog.text
    ACC.set_password(BOSS, PW); caplog.clear()
    monkeypatch.delenv("LIMINAL_ADMIN_PASSWORD")
    ACC.set_up_admins()                                                      # the temporary password is no longer needed
    assert ACC.authenticate(BOSS, PW) and not caplog.text
    ACC.create_account("old@b.co", PW)
    monkeypatch.setenv("LIMINAL_ADMIN_EMAIL", f"{BOSS},old@b.co"); ACC.set_up_admins()
    assert caplog.text.count("admin_promoted") == 1 and "old@b.co" in caplog.text and ACC.authenticate("old@b.co", PW)
    ACC.set_up_admins(); assert caplog.text.count("admin_promoted") == 1     # told once
    monkeypatch.setenv("LIMINAL_ADMIN_EMAIL", "new@b.co")
    with pytest.raises(RuntimeError, match="new@b.co"):
        with TestClient(A.app):
            pass
    monkeypatch.setenv("LIMINAL_ADMIN_PASSWORD", "short")
    with pytest.raises(RuntimeError, match="10 to"):
        ACC.set_up_admins()


def test_nobody_can_sign_up_as_an_admin():
    for e in (BOSS, " Boss@B.co "):
        r = client().post("/v1/auth/signup", json={"email": e, "password": PW})
        assert r.status_code == 403, r.text
    assert ACC.list_accounts() == []


def test_settings_page(boss):
    key = boss.post("/v1/admin/keys", json={"name": "pilot"}).json()["key"]
    r = boss.put("/v1/admin/settings/memory-cap", json={"value": "2"}).json()["settings"]
    assert r["memory-cap"] == {"value": "2", "from": "server"}
    r = boss.put("/v1/admin/settings/memory-billing", json={"value": "off", "key": "pilot"}).json()["settings"]
    assert r["memory-billing"] == {"value": "off", "from": "key"} and r["memory-cap"]["from"] == "server"
    c, h = TestClient(A.app), {"Authorization": f"Bearer {key}"}
    rows = [{"key": "k", "value": "v", "source": "tool"}] * 3
    assert c.post("/v1/memory/record", json={"records": rows[:2]}, headers=h).status_code == 200
    assert c.post("/v1/memory/record", json={"records": rows[:1]}, headers=h).status_code == 409
    row = boss.get("/v1/admin/keys", params={"search": "PIL"}).json()["keys"][0]
    assert row["records"] == 2 and row["own_settings"] == 1 and "mem_owner" not in row
    assert boss.delete("/v1/admin/settings/memory-cap").json()["settings"]["memory-cap"]["from"] == "default"
    for name, value in (("memory-cap", "0"), ("memory-billing", "maybe"), ("nope", "1")):
        assert boss.put(f"/v1/admin/settings/{name}", json={"value": value}).status_code == 400
    assert boss.put("/v1/admin/settings/memory-cap", json={"value": "5", "key": "nobody"}).status_code == 404
    assert log(boss)[:4] == [(BOSS, "reset memory-cap", "server", "2", "not set"), (BOSS, "set memory-billing", "pilot", "not set", "off"),
                             (BOSS, "set memory-cap", "server", "not set", "2"), (BOSS, "create key", "pilot", None, "$0 credit")]


def test_keys_page(boss):
    made = boss.post("/v1/admin/keys", json={"name": " a/b ?&key ", "credit": 1.5})
    key = made.json()["key"]; name = made.json()["name"]
    assert made.status_code == 201 and name == "a/b ?&key" and B.lookup(key)["credit_usd"] == 1.5
    assert boss.post("/v1/admin/keys", json={"name": name}).status_code == 400                     # the name is taken
    assert boss.post("/v1/admin/keys/top-up", json={"name": name, "amount": 2}).json()["credit_usd"] == 3.5
    for bad in (0, -1, 1e9, "NaN"):
        assert boss.post("/v1/admin/keys/top-up", json={"name": name, "amount": bad}).status_code == 422
    assert boss.post("/v1/admin/keys", json={"name": "  "}).status_code == 422
    assert boss.post("/v1/admin/keys/active", json={"name": name, "active": False}).status_code == 200 and not B.lookup(key)["active"]
    assert boss.post("/v1/admin/keys/active", json={"name": name, "active": False}).status_code == 200    # no change, no log line
    assert boss.post("/v1/admin/keys/active", json={"name": name, "active": True}).status_code == 200 and B.lookup(key)["active"]
    assert boss.post("/v1/admin/keys/active", json={"name": "nobody", "active": True}).status_code == 404
    listed = boss.get("/v1/admin/keys")
    assert key not in listed.text and B.hash_key(key) not in listed.text and listed.json()["keys"][0]["hint"] == key[-4:]
    assert [x[1:] for x in log(boss)[:4]] == [("enable key", name, "off", "on"), ("disable key", name, "on", "off"),
                                              ("top up key", name, "$1.5", "$3.5"), ("create key", name, None, "$1.5 credit")]
    assert key not in boss.get("/v1/admin/changes").text


def test_overview(boss, monkeypatch):
    empty = boss.get("/v1/admin/overview").json()
    assert empty["customers"] == [] and len(empty["daily"]) == 30 and empty["accounts"] == 1 and empty["credit_held_usd"] == 0
    acct = ACC.create_account("u@b.co", PW, 10)
    one, two = (ACC.create_key(acct, n)["key"] for n in "ab")
    solo, broke, off = B.create_key("solo", 5), B.create_key("broke", 0.02), B.create_key("off", 7)
    B.set_active("off", False)
    real, now = B.time.time, B.time.time()
    def call(key, ago, amount, upstream=0.0, model="liminal/decide", docs=0):
        monkeypatch.setattr(B.time, "time", lambda: now - ago * 86400)
        B.charge(B.hash_key(key), model, amount, upstream, docs, False, False)
        monkeypatch.setattr(B.time, "time", real)
    call(one, 0, 1); call(two, 10, 2, 0.5, "liminal/documents", 3); call(two, 40, 4)        # the last one is too old to count
    call(solo, 1, 0.25); call(broke, 0, 0.02)
    o = boss.get("/v1/admin/overview").json()
    assert [(c["name"], c["account"], c["requests"], c["charged_usd"], c["charged_7d_usd"], c["credit_usd"], c["low"]) for c in o["customers"]] == [
        ("broke", False, 1, 0.02, 0.02, 0, True), ("u@b.co", True, 2, 3, 1, 3, False), ("solo", False, 1, 0.25, 0.25, 4.75, False)]
    assert (o["customers_total"], o["customers_7d"], o["accounts"], o["active_keys"]) == (3, 3, 2, 4)
    assert o["credit_held_usd"] == 7.75 and o["upstream_cost_usd"] == 0.5               # a disabled key's credit cannot be spent
    assert sum(d["requests"] for d in o["daily"]) == 4 and round(sum(d["charged_usd"] for d in o["daily"]), 6) == 3.27
    assert o["by_model"]["liminal/documents"] == {"requests": 1, "documents": 3, "charged_usd": 2} and o["by_model"]["liminal/decide"]["requests"] == 3


def test_accounts_page(boss):
    r = boss.post("/v1/admin/accounts", json={"email": "New@B.co", "credit": 5}); made = r.json()
    assert r.status_code == 201 and made["email"] == "new@b.co"
    assert boss.post("/v1/admin/accounts", json={"email": "new@b.co"}).status_code == 409
    assert boss.post("/v1/admin/accounts", json={"email": "nope"}).status_code == 400
    assert boss.post("/v1/admin/accounts/top-up", json={"email": "new@b.co", "amount": 1}).json()["credit_usd"] == 6
    assert boss.post("/v1/admin/accounts/top-up", json={"email": "who@b.co", "amount": 1}).status_code == 404
    a = boss.get("/v1/admin/accounts").json()["accounts"]
    assert [(x["email"], x["admin"], x["temporary_password"]) for x in a] == [("new@b.co", False, True), (BOSS, True, False)]
    user = login("new@b.co", made["password"])
    assert user.get("/v1/account/keys").status_code == 403
    assert user.post("/v1/auth/password", json={"password": PW}).status_code == 200 and user.get("/v1/account/keys").status_code == 200
    assert made["password"] not in boss.get("/v1/admin/changes").text


def test_lists_page_and_search_is_literal(boss):
    for i in range(5):
        B.create_key(f"k{i}_x%", 0)
    a = boss.get("/v1/admin/keys", params={"limit": 3}).json(); b = boss.get("/v1/admin/keys", params={"limit": 3, "offset": a["next"]}).json()
    assert len({k["name"] for k in a["keys"] + b["keys"]}) == 5 and b["next"] is None
    assert len(boss.get("/v1/admin/keys", params={"search": "_x%"}).json()["keys"]) == 5
    assert boss.get("/v1/admin/keys", params={"search": "k%x"}).json()["keys"] == []
    p = boss.get("/v1/admin/changes", params={"limit": 4}).json(); q = boss.get("/v1/admin/changes", params={"limit": 4, "before": p["next"]}).json()
    assert len(p["changes"]) == 4 and len(q["changes"]) == 2 and q["next"] is None


def test_command_line_changes_are_logged_too(boss, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["admin", "create-key", "--name", "acme", "--credit", "1"]); CLI.main()
    monkeypatch.setattr("sys.argv", ["admin", "set", "memory-cap", "9", "--name", "acme"]); CLI.main()
    assert log(boss)[:2] == [("command line", "set memory-cap", "acme", "not set", "9"), ("command line", "create key", "acme", None, "$1 credit")]


def test_a_key_from_before_the_upgrade_gets_its_record_count(boss):
    key = B.create_key("old", 1)
    with B.DB.write() as c:
        c.execute("UPDATE keys SET mem_owner = NULL")
    row = lambda: next(k for k in boss.get("/v1/admin/keys").json()["keys"] if k["name"] == "old")  # noqa: E731
    assert row()["records"] is None
    TestClient(A.app).post("/v1/memory/record", json={"key": "k", "value": "v", "source": "tool"}, headers={"Authorization": f"Bearer {key}"})
    assert row()["records"] == 1
