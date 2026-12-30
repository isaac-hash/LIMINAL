"""Where customers and calls are, how answers were labelled, and the fixed-question checks on the admin page."""
import gzip, json
from types import SimpleNamespace

import pytest

from liminal_api import accounts as ACC, app as A, billing as B, geo, quality as Q
from tests.test_admin import PW, boss, client, log, login, server  # noqa: F401  (fixtures)

CSV = "1.0.0.0,1.0.0.255,AU\n5.0.0.0,5.255.255.255,NG\n9.0.0.0,9.0.0.9,ZZ\n2a00::,2a00:ffff:ffff:ffff:ffff:ffff:ffff:ffff,GB\n"
CLAIMS = {"claims": [{"quantity": "x", "value": 5, "source": "a", "source_type": "official"}, {"quantity": "x", "value": 5, "source": "b", "source_type": "news"},
                     {"quantity": "x", "value": 90, "source": "c", "source_type": "blog"}]}


def ask(key, **headers):
    r = client().post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}", **headers}, json={
        "model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(CLAIMS)}]})
    assert r.status_code == 200, r.text
    return r.json()["liminal"]["decisions"][0]["trust"]


def view(c, **q):
    return c.get("/v1/admin/overview", params=q).json()


def test_country_of_an_address(tmp_path, monkeypatch):
    f = tmp_path / "ip.csv.gz"; f.write_bytes(gzip.compress(CSV.encode()))
    t = geo.Table(f)
    assert [t.find(x) for x in ("1.0.0.0", "1.0.0.255", "1.0.1.0", "0.0.0.1", "5.6.7.8", "::ffff:5.6.7.8", "2a00:1::9", "2b00::1", "9.0.0.1", "testclient", "")] \
        == ["AU", "AU", "", "", "NG", "NG", "GB", "", "", "", ""]
    monkeypatch.setattr(geo, "_table", None)
    monkeypatch.setenv("LIMINAL_GEOIP_FILE", str(tmp_path / "bad.csv")); (tmp_path / "bad.csv").write_text("<html>")
    geo._load(); assert geo._table is None and not geo.on()                  # a bad list does not stop the server
    monkeypatch.setenv("LIMINAL_GEOIP_FILE", str(f)); geo._load(); assert geo.on()
    req = SimpleNamespace(client=SimpleNamespace(host="5.6.7.8"), headers={"cf-ipcountry": "GB"})
    assert geo.of(req) == "NG"                                               # a header nobody configured is ignored
    monkeypatch.setenv("LIMINAL_COUNTRY_HEADER", "cf-ipcountry"); assert geo.of(req) == "GB"
    req.headers = {"cf-ipcountry": "T1"}; assert geo.of(req) == ""


def test_overview_by_country(boss, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LIMINAL_COUNTRY_HEADER", "x-country")
    acct = ACC.create_account("ada@b.co", PW, 1, country="ng"); ada = ACC.create_key(acct, "k")["key"]
    lone, nowhere = B.create_key("Lone", 1, country="GB"), B.create_key("Nowhere", 1)
    ask(ada, **{"x-country": "US"}); ask(ada, **{"x-country": "US"}); ask(lone, **{"x-country": "US"}); ask(nowhere)
    o = view(boss)
    places = lambda by: {p["country"]: (p["requests"], p["customers"]) for p in o["countries"][by]}  # noqa: E731
    assert places("customer") == {"NG": (2, 1), "GB": (1, 1), None: (1, 1)} and places("request") == {"US": (3, 2), None: (1, 1)}
    assert {c["name"]: c["country"] for c in o["customers"]} == {"ada@b.co": "NG", "Lone": "GB", "Nowhere": None}
    calls = lambda v: (sum(d["requests"] for d in v["daily"]), sorted(c["name"] for c in v["customers"]), v["by_model"].get("liminal/decide", {}).get("requests"))  # noqa: E731
    assert calls(o) == (4, ["Lone", "Nowhere", "ada@b.co"], 4)
    ng = view(boss, country="NG"); assert calls(ng) == (2, ["ada@b.co"], 2) and ng["countries"] == o["countries"]
    assert calls(view(boss, country="US", by="request")) == (3, ["Lone", "ada@b.co"], 3)
    B.charge(B.hash_key(lone), "m", 0.9, 0, 0, False, False)                 # low because of a call from nowhere, also when filtered
    c = {x["name"]: x for x in view(boss, country="US", by="request")["customers"]}["Lone"]
    assert c["low"] and c["charged_7d_usd"] > 0.9 > c["charged_usd"]
    assert calls(view(boss, country="unknown")) == (1, ["Nowhere"], 1) and calls(view(boss, country="FR")) == (0, [], None)
    assert boss.get("/v1/admin/overview?country=QQ").status_code == 400 and boss.get("/v1/admin/overview?by=x").status_code == 422


def test_setting_a_country(boss):  # noqa: F811
    c = client()
    assert c.post("/v1/auth/signup", json={"email": "new@b.co", "password": PW, "country": "QQ"}).status_code == 400
    assert c.post("/v1/auth/signup", json={"email": "new@b.co", "password": PW, "country": "KE"}).status_code == 201
    assert boss.post("/v1/admin/accounts", json={"email": "inv@b.co", "country": "GH"}).status_code == 201
    assert boss.post("/v1/admin/keys", json={"name": "K", "country": "ZA"}).status_code == 201
    assert {a["email"]: a["country"] for a in boss.get("/v1/admin/accounts").json()["accounts"]} == {"new@b.co": "KE", "inv@b.co": "GH", "boss@b.co": None}
    assert boss.post("/v1/admin/accounts/country", json={"email": "new@b.co", "country": "UG"}).json() == {"country": "UG"}
    assert boss.post("/v1/admin/keys/country", json={"name": "K", "country": None}).json() == {"country": None}
    assert log(boss)[:2] == [("boss@b.co", "set country", "K", "ZA", None), ("boss@b.co", "set country", "new@b.co", "KE", "UG")]
    own = ACC.create_key(1, "mine")["id"]
    assert boss.post("/v1/admin/keys/country", json={"name": own, "country": "NG"}).status_code == 400          # its account decides
    assert boss.post("/v1/admin/keys/country", json={"name": "none", "country": "NG"}).status_code == 404
    assert boss.post("/v1/admin/accounts/country", json={"email": "no@b.co", "country": "NG"}).status_code == 404


def test_labels_are_counted(boss):  # noqa: F811
    key = B.create_key("K", 1); H = {"Authorization": f"Bearer {key}"}; said = [ask(key), ask(key)]
    B.charge(B.hash_key(key), "old", 0.01, 0, 0, False, False)                                                   # not counted: no labels
    c = client()
    c.post("/v1/memory/record", headers=H, json={"records": [{"key": "a", "value": "1", "source": "tool"}, {"key": "b", "value": "1", "source": "agent"}]})
    facts = c.post("/v1/memory/current", headers=H, json={"keys": ["a", "b", "c"]}).json()["facts"]
    assert [f["decision"] for f in facts] == ["trust", "check", "unknown"]
    live = boss.get("/v1/admin/quality").json()["live"]
    assert live["by_model"] == {"liminal/decide": {"trust": said.count("trust"), "check": said.count("check"), "unknown": 0},
                                "liminal/memory-current": {"trust": 1, "check": 1, "unknown": 1}}
    assert len(live["daily"]) == 30 and sum(d["trust"] + d["check"] + d["unknown"] for d in live["daily"]) == 5


@pytest.mark.parametrize("suite, n, right, trusted", [("decide", 26, 25, 12), ("decide-1", 26, 25, 12), ("decide-2", 26, 25, 12), ("decide-many", 26, 25, 13), ("memory", 633, 633, 559)])
def test_fixed_questions(boss, suite, n, right, trusted):  # noqa: F811
    """The published results (SUMMARY AL, BD), from the served models. decide: 13 -> 12 trusted since BT (the uncalibrated
    default needs two independent sources; the companies income tax rate has one)."""
    r = boss.post("/v1/admin/quality/run", json={"suite": suite}).json()
    assert (r["total"], r["correct"], r["trusted"], r["trusted_wrong"]) == (n, right, trusted, 0) and len(r["misses"]) == n - right
    s = {x["suite"]: x for x in boss.get("/v1/admin/quality").json()["suites"]}
    assert s[suite]["questions"] == n and s[suite]["runs"] == [r] and r["version"] == s[suite]["version"] and r["who"] == "boss@b.co"


def test_documents_check_and_refusals(boss, monkeypatch):  # noqa: F811
    qs = Q.questions()["documents"]
    fake = SimpleNamespace(answer=lambda q: {"answers": next(x for x in qs if x["question"] == q.question)["answers"] if q.question != qs[0]["question"] else ["1921"],
                                             "trust": "trust", "usage": {"cost": 0.001}})
    monkeypatch.setitem(A.app.state.engines, "documents", lambda: fake)
    r = boss.post("/v1/admin/quality/run", json={"suite": "documents"}).json()
    assert (r["total"], r["correct"], r["trusted_wrong"], r["cost_usd"]) == (10, 9, 1, 0.01)
    assert r["misses"] == [{"question": qs[0]["question"], "expected": "1874", "got": "1921", "trusted": True}]

    def no_key(q):
        raise RuntimeError("no upstream key: set LIMINAL_UPSTREAM_KEY (or OPENROUTER_API_KEY)")
    monkeypatch.setitem(A.app.state.engines, "documents", lambda: SimpleNamespace(answer=no_key))
    r = boss.post("/v1/admin/quality/run", json={"suite": "documents"})
    assert r.status_code == 502 and "no upstream key" in r.text and boss.post("/v1/admin/quality/run", json={"suite": "x"}).status_code == 404
    with Q._running:
        assert boss.post("/v1/admin/quality/run", json={"suite": "decide"}).status_code == 409
    assert len({s["suite"]: s for s in boss.get("/v1/admin/quality").json()["suites"]}["documents"]["runs"]) == 1        # failures are not saved
