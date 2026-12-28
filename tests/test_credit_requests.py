"""Asking for credit: one open request per account, seen by admins only, closed by a top-up or a dismissal."""
import pytest

from liminal_api import accounts as ACC
from tests.test_admin import boss, client, log, server  # noqa: F401  (fixtures)

URL, ADMIN = "/v1/account/credit-request", "/v1/admin/credit-requests"


def user(email):
    c = client()
    assert c.post("/v1/auth/signup", json={"email": email, "password": "correct horse battery"}).status_code == 201
    return c


def ask(c, amount=10, note=""):
    r = c.post(URL, json={"amount": amount, "note": note})
    assert r.status_code == 200, r.text
    return r.json()["request"]


def waiting(c):
    return [(r["email"], r["amount_usd"], r["note"]) for r in c.get(ADMIN).json()["requests"]]


def test_ask_change_and_top_up(boss):  # noqa: F811
    a, b = user("a@b.co"), user("b@b.co")
    assert a.get(URL).json() == {"request": None}
    ask(a, 5, " hello "); ask(b, 7)
    assert waiting(boss) == [("a@b.co", 5, "hello"), ("b@b.co", 7, "")] and b.get(URL).json()["request"]["amount_usd"] == 7
    ask(a, 20, "more")                                   # replaces it, and does not add credit
    assert waiting(boss) == [("b@b.co", 7, ""), ("a@b.co", 20, "more")] and boss.get(ADMIN).json()["total"] == 2
    assert a.get("/v1/usage").json()["credit_remaining_usd"] == 0
    assert boss.post("/v1/admin/accounts/top-up", json={"email": "a@b.co", "amount": 20}).status_code == 200
    assert waiting(boss) == [("b@b.co", 7, "")] and a.get(URL).json() == {"request": None}


def test_top_up_through_a_key_closes_it_but_taking_credit_away_does_not(boss):  # noqa: F811
    a = user("a@b.co"); a.post("/v1/account/keys", json={"label": "ci"})
    ACC.top_up("a@b.co", 5); ask(a)
    ACC.top_up("a@b.co", -1)
    assert len(waiting(boss)) == 1
    name = boss.get("/v1/admin/keys").json()["keys"][0]["name"]
    assert boss.post("/v1/admin/keys/top-up", json={"name": name, "amount": 1}).status_code == 200
    assert waiting(boss) == []


def test_dismiss(boss):  # noqa: F811
    a = user("a@b.co"); ask(a)
    assert boss.post(ADMIN + "/dismiss", json={"email": "a@b.co"}).status_code == 200
    assert a.get(URL).json() == {"request": None} and log(boss)[0][1:3] == ("dismiss credit request", "a@b.co")
    assert boss.post(ADMIN + "/dismiss", json={"email": "a@b.co"}).status_code == 404


@pytest.mark.parametrize("body", [{}, {"amount": 0}, {"amount": -5}, {"amount": 10_001}, {"amount": "x"}, {"amount": 5, "note": "x" * 501}])
def test_bad_requests_are_refused(body):
    c = user("a@b.co")
    assert c.post(URL, json=body).status_code == 422 and c.get(URL).json() == {"request": None}


def test_who_may_ask_and_how_often():
    assert client().get(URL).status_code == 401 and client().post(URL, json={"amount": 5}).status_code == 401
    c = user("a@b.co")
    assert c.post(URL, json={"amount": 5}, headers={"X-Liminal-App": "0"}).status_code == 403
    assert c.get(ADMIN).status_code == 404
    assert [c.post(URL, json={"amount": 5}).status_code for _ in range(9)][-1] == 429


def test_the_402_message_says_what_to_do():
    c = user("a@b.co"); key = c.post("/v1/account/keys", json={"label": "ci"}).json()["key"]
    r = client().post("/v1/memory/record", headers={"Authorization": f"Bearer {key}"}, json={"key": "a", "value": "1", "source": "user"})
    assert r.status_code == 402 and "Request credit on your dashboard" in r.json()["error"]["message"]
