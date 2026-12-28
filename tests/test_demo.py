"""The public demo: works without a key on a server that bills, runs only its own examples, and leaves nothing behind."""
import copy

import pytest

from liminal_api import app as A, billing as B, demo as DEMO
from tests.test_admin import client, server  # noqa: F401  (fixtures)


@pytest.fixture(autouse=True)
def fresh():
    DEMO.by_visitor.seen.clear(); DEMO.everyone.seen.clear()


def test_every_example_runs_without_a_key():
    c, before = client(), copy.deepcopy((DEMO.CASES, DEMO.STEPS))
    page = c.get("/v1/demo").json()
    trust = {x["id"]: c.post(f"/v1/demo/decide/{x['id']}").json()["decisions"][0] for x in page["decide"]}
    assert trust["mixed"]["value"] == 39654385 and trust["mixed"]["trust"] == "trust" and trust["weak"]["trust"] == "check"
    asks = [i for i, s in enumerate(page["memory"]) if s["kind"] == "ask"]
    facts = [[(f["value"], f["decision"]) for f in c.post(f"/v1/demo/memory/{i}").json()["facts"]] for i in asks]
    assert facts == [[("failing", "check")], [("passing", "trust")], [("bun", "trust"), (None, "unknown")]]
    assert (DEMO.CASES, DEMO.STEPS) == before


def test_nothing_else_is_open_and_nothing_is_stored():
    c = client()
    for path in ("decide/other", "memory/0", "memory/-1", "memory/99"):
        assert c.post(f"/v1/demo/{path}").status_code == 404
    claims = {"claims": [{"quantity": "x", "value": 1, "source": "mine", "source_type": "blog"}]}
    assert c.post("/v1/demo/decide/mixed", json=claims).json()["decisions"][0]["value"] == 39654385      # a body is ignored
    c.post("/v1/demo/memory/3")
    with A._mem().store.read() as db:
        assert db.execute("SELECT COUNT(*) FROM records WHERE quote = ?", ("pytest: 42 passed",)).fetchone()[0] == 0
    with B.DB.read() as db:
        assert db.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 0
    chat = {"model": "liminal/decide", "messages": [{"role": "user", "content": "{}"}]}
    assert c.post("/v1/chat/completions", json=chat).status_code == 401
    assert c.post("/v1/memory/current", json={"namespace": "x", "keys": ["y"]}).status_code == 401


def test_limits(monkeypatch):
    c = client()
    monkeypatch.setattr(DEMO.by_visitor, "limit", 2)
    codes = [c.post("/v1/demo/memory/3").status_code for _ in range(3)]
    r = c.post("/v1/demo/decide/mixed")
    assert codes == [200, 200, 429] and r.status_code == 429 and r.headers["retry-after"] == "60" and "busy" in r.json()["error"]["message"]
    DEMO.by_visitor.seen.clear(); monkeypatch.setattr(DEMO.everyone, "limit", 2); DEMO.everyone.seen["all"] = DEMO.everyone.seen["all"][:2]
    assert c.post("/v1/demo/memory/3").status_code == 429                  # a new visitor, but the server's own limit is reached
