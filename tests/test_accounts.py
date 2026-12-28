"""Web-app accounts: sign-in, sessions, keys on one shared balance, history, and isolation between accounts."""
import json, os, sqlite3, tempfile, time

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from liminal_api import account_routes as AR, accounts as ACC, app as A, billing as B  # noqa: E402

APP = {"X-Liminal-App": "1"}
PW = "correct horse battery"
DECIDE = {"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(
    {"claims": [{"quantity": "x", "value": 1, "source_type": "official"}]})}]}


@pytest.fixture(autouse=True)
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("LIMINAL_DB", str(tmp_path / "b.db"))
    monkeypatch.setenv("LIMINAL_BILLING", "1")
    monkeypatch.setenv("LIMINAL_SIGNUP", "1")
    monkeypatch.setenv("LIMINAL_API_KEYS", "admin-key")
    monkeypatch.setattr(ACC, "_N", 2 ** 8)   # cheap password hashing, so the tests are quick
    AR.by_ip.seen.clear(); AR.by_login.seen.clear(); A._limiter.buckets.clear()


def browser(email=None, base="http://localhost"):
    c = TestClient(A.app, base_url=base, headers=APP)
    if email:
        r = c.post("/v1/auth/signup", json={"email": email, "password": PW})
        assert r.status_code == 201, r.text
    return c


def new_key(c, label="ci"):
    r = c.post("/v1/account/keys", json={"label": label})
    assert r.status_code == 201, r.text
    return r.json()


def decide(key, **headers):
    return TestClient(A.app).post("/v1/chat/completions", json=DECIDE, headers={"Authorization": f"Bearer {key}", **headers})


def test_sign_up_out_and_in():
    c = browser("Ada@Example.com")
    assert c.get("/v1/auth/session").json() == {"accounts": True, "signup": True, "email": "ada@example.com",
                                                  "admin": False, "must_change_password": False}
    old = c.cookies[AR.COOKIE]
    c.post("/v1/auth/logout")
    assert c.get("/v1/account/keys").status_code == 401
    assert ACC.session_account(old) is None   # ended on the server, not just forgotten by the browser
    wrong = c.post("/v1/auth/login", json={"email": "ada@example.com", "password": "not the password"})
    unknown = c.post("/v1/auth/login", json={"email": "bob@example.com", "password": PW})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json() == unknown.json()
    assert c.post("/v1/auth/login", json={"email": "ada@example.com ", "password": PW}).status_code == 200
    assert c.get("/v1/account/keys").status_code == 200


def test_session_cookie_flags():
    local = browser().post("/v1/auth/signup", json={"email": "a@b.co", "password": PW}).headers["set-cookie"].lower()
    assert "httponly" in local and "samesite=strict" in local and "secure" not in local
    public = browser(base="https://api.example.com").post("/v1/auth/login", json={"email": "a@b.co", "password": PW})
    assert "secure" in public.headers["set-cookie"].lower()


def test_refusals(monkeypatch):
    c = browser("a@b.co")
    assert c.post("/v1/auth/signup", json={"email": "A@b.co", "password": PW}).status_code == 409
    for bad in ({"email": "a2@b.co", "password": "short"}, {"email": "nope", "password": PW}):
        assert c.post("/v1/auth/signup", json=bad).status_code == 400
    for malformed in ({"email": 3, "password": PW}, {"email": "a2@b.co", "password": PW * 20}, []):
        r = c.post("/v1/auth/signup", json=malformed)
        assert r.status_code == 422 and r.json()["error"]["message"] and PW not in r.text   # never echoes the input
    # a cross-site form post cannot set the header, so it changes nothing
    assert c.post("/v1/account/keys", json={"label": "x"}, headers={"X-Liminal-App": ""}).status_code == 403
    monkeypatch.delenv("LIMINAL_SIGNUP")
    assert c.post("/v1/auth/signup", json={"email": "c@b.co", "password": PW}).status_code == 403
    monkeypatch.delenv("LIMINAL_BILLING")
    assert c.get("/v1/auth/session").json()["accounts"] is False
    assert c.get("/v1/account/keys").status_code == 404


def test_guessing_is_throttled():
    c = browser()
    codes = [c.post("/v1/auth/login", json={"email": "a@b.co", "password": "guess guess"}).status_code for _ in range(9)]
    assert codes == [401] * 8 + [429]


def test_expired_session_is_refused():
    c = browser("a@b.co")
    with B.DB.write() as db:
        db.execute("UPDATE sessions SET expires = ?", (time.time() - 1,))
    assert c.get("/v1/account/keys").status_code == 401


def test_keys_share_the_account_balance_and_revoking_stops_them():
    c = browser("a@b.co")
    k1, k2 = new_key(c, "one"), new_key(c, "two")
    assert decide(k1["key"]).status_code == 402          # signing up gives no credit
    ACC.top_up("a@b.co", 0.00025)
    assert decide(k1["key"]).status_code == 200 and decide(k2["key"]).status_code == 200
    assert decide(k1["key"]).status_code == 402          # two calls spent the one balance
    assert c.get("/v1/usage").json()["credit_remaining_usd"] == pytest.approx(0.00005)
    B.top_up(k1["id"], 1.0)                              # the admin's per-key top-up reaches the account
    assert c.delete(f"/v1/account/keys/{k1['id']}").status_code == 200
    assert decide(k1["key"]).status_code == 401 and decide(k2["key"]).status_code == 200
    assert c.patch(f"/v1/account/keys/{k2['id']}", json={"label": "prod"}).status_code == 200
    listed = c.get("/v1/account/keys")
    assert [(k["label"], k["active"], k["requests"]) for k in listed.json()["keys"]] == [("prod", True, 2), ("one", False, 1)]
    assert k1["key"] not in listed.text and k2["key"] not in listed.text


def test_usage_answers_for_the_key_or_the_signed_in_account():
    c = browser("a@b.co"); ACC.top_up("a@b.co", 1)
    k1, k2 = new_key(c), new_key(c)
    for k in (k1, k1, k2):
        decide(k["key"])
    mine = c.get("/v1/usage").json()
    assert mine["metered"] and mine["by_model"]["liminal/decide"]["requests"] == 3
    assert len(mine["daily"]) == 30 and mine["daily"][-1]["requests"] == 3
    # an explicit key wins over the session, and a bad key is never rescued by it
    assert c.get("/v1/usage", headers={"Authorization": f"Bearer {k2['key']}"}).json()["by_model"]["liminal/decide"]["requests"] == 1
    assert c.get("/v1/usage", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert browser().get("/v1/usage").status_code == 401


def test_request_history_pages():
    c = browser("a@b.co"); ACC.top_up("a@b.co", 1)
    k = new_key(c)
    for i in range(5):
        decide(k["key"], **{"x-request-id": f"r{i}"})
    a = c.get("/v1/account/requests?limit=3").json()
    b = c.get(f"/v1/account/requests?limit=3&before={a['next']}").json()
    assert [r["request_id"] for r in a["requests"] + b["requests"]] == ["r4", "r3", "r2", "r1", "r0"] and b["next"] is None
    assert a["requests"][0]["charged_usd"] == 0.0001 and a["requests"][0]["key"] == "ci"


def test_memory_history():
    c = browser("a@b.co"); k = new_key(c)
    ACC.top_up("a@b.co", 1)                 # memory calls are charged
    h = {"Authorization": f"Bearer {k['key']}"}
    recs = [{"namespace": "run", "key": "tests", "value": "failing", "source": "tool", "step": 1},
            {"namespace": "run", "key": "tests", "value": "passing", "source": "agent", "step": 2},
            {"namespace": "run", "key": "branch", "value": "main", "source": "tool", "step": 3}]
    assert TestClient(A.app).post("/v1/memory/record", json={"records": recs}, headers=h).status_code == 200
    facts = c.get("/v1/account/memory", params={"key_id": k["id"]}).json()
    assert [(f["key"], f["records"]) for f in facts["facts"]] == [("branch", 1), ("tests", 2)] and facts["next"] is None
    one = c.get("/v1/account/memory/fact", params={"key_id": k["id"], "namespace": "run", "key": "tests"}).json()
    assert one["current"]["decision"] == "check" and [r["value"] for r in one["records"]] == ["failing", "passing"]


def test_one_account_cannot_touch_anothers():
    a, b = browser("a@b.co"), browser("b@b.co")
    k = new_key(a); ACC.top_up("a@b.co", 1); decide(k["key"])
    url = f"/v1/account/keys/{k['id']}"
    assert b.delete(url).status_code == b.patch(url, json={"label": "mine"}).status_code == 404
    assert b.get("/v1/account/memory", params={"key_id": k["id"]}).status_code == 404
    assert b.get("/v1/account/memory/fact", params={"key_id": k["id"], "namespace": "d", "key": "k"}).status_code == 404
    assert b.get("/v1/account/requests", params={"key_id": k["id"]}).json()["requests"] == []
    assert b.get("/v1/account/keys").json()["keys"] == [] and b.get("/v1/usage").json()["by_model"] == {}
    assert b.post("/v1/account/keys/claim", json={"key": k["key"]}).status_code == 409
    assert decide(k["key"]).status_code == 200


def test_claiming_an_admin_key_moves_its_credit_and_history():
    key = B.create_key("acme", 2.0); decide(key)
    c = browser("a@b.co")
    r = c.post("/v1/account/keys/claim", json={"key": key})
    assert r.status_code == 200 and r.json()["credit_moved_usd"] == pytest.approx(1.9999)
    assert c.post("/v1/account/keys/claim", json={"key": key}).status_code == 409   # credit moves once
    u = c.get("/v1/usage").json()
    assert u["credit_remaining_usd"] == pytest.approx(1.9999) and u["by_model"]["liminal/decide"]["requests"] == 1
    assert decide(key).status_code == 200 and B.list_keys()[0]["credit_usd"] == pytest.approx(1.9998)
    assert c.post("/v1/account/keys/claim", json={"key": "admin-key"}).status_code == 404


@pytest.mark.skipif(bool(os.environ.get("DATABASE_URL")), reason="an old SQLite file")
def test_a_database_from_before_accounts_is_upgraded(tmp_path):
    db = sqlite3.connect(tmp_path / "b.db")
    db.execute("CREATE TABLE keys (key_hash TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
               "credit_usd REAL NOT NULL CHECK (credit_usd >= 0), active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")
    db.execute("CREATE TABLE usage (ts REAL NOT NULL, key_hash TEXT NOT NULL, model TEXT NOT NULL, "
               "documents INTEGER NOT NULL, verify INTEGER NOT NULL, byok INTEGER NOT NULL, upstream_cost_usd REAL NOT NULL, "
               "charged_usd REAL NOT NULL)")
    db.execute("INSERT INTO keys VALUES (?,?,?,1,?)", (B.hash_key("lim_old"), "old", 1.0, 1.0)); db.commit(); db.close()
    assert decide("lim_old").status_code == 200
    assert B.lookup("lim_old")["credit_usd"] == pytest.approx(0.9999)


def test_password_reset_signs_out_everywhere():
    c = browser("a@b.co")
    ACC.set_password("a@b.co", "another long password")
    assert c.get("/v1/account/keys").status_code == 401
    assert ACC.authenticate("a@b.co", PW) is None and ACC.authenticate("a@b.co", "another long password")
