"""The database layer: Postgres and SQLite behave the same, and stay correct with many writers (see tests/conftest.py)."""
import json, os, sqlite3, tempfile, threading

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from liminal_api import accounts as ACC, app as A, billing as B, copy_memory as CM, db as DBL, memory as MEM  # noqa: E402

postgres = pytest.mark.skipif(not DBL.url(), reason="set LIMINAL_TEST_DATABASE_URL")
PW = "correct horse battery"


@pytest.fixture(autouse=True)
def files(monkeypatch, tmp_path):
    monkeypatch.setenv("LIMINAL_DB", str(tmp_path / "b.db")); monkeypatch.setenv("LIMINAL_BILLING", "1")
    monkeypatch.setenv("LIMINAL_API_KEYS", "own-key"); A._limiter.buckets.clear()


def together(n, f):
    out, errors = [], []

    def run(i):
        try:
            out.append(f(i))
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errors, errors
    return out


def test_concurrent_charges_never_lose_or_overspend():
    acct = ACC.create_account("a@b.co", PW, 1.0)
    keys = [B.hash_key(ACC.create_key(acct, f"k{i}")["key"]) for i in range(3)]
    together(30, lambda i: B.charge(keys[i % 3], "m", 0.05, 0, 0, False, False))         # asks for 1.50 of 1.00
    u = ACC.usage(acct)
    assert u["credit_remaining_usd"] == pytest.approx(0, abs=1e-9) and u["by_model"]["m"]["requests"] == 30
    assert u["by_model"]["m"]["charged_usd"] == pytest.approx(1.0)


def test_concurrent_top_ups_and_charges_add_up():
    B.create_key("k", 10.0); h = B.hash_key(key := B.create_key("k2", 10.0))
    together(20, lambda i: B.top_up("k2", 1.0) if i % 2 else B.charge(h, "m", 0.5, 0, 0, False, False))
    assert B.lookup(key)["credit_usd"] == pytest.approx(10 + 10 - 5)


def test_a_key_is_claimed_once_and_its_credit_moves_once():
    key = B.create_key("k", 5.0)
    ids = [ACC.create_account(f"u{i}@b.co", PW) for i in range(6)]

    def claim(i):
        try:
            ACC.claim_key(ids[i], key); return 1
        except ACC.AccountError:
            return 0
    assert sum(together(6, claim)) == 1
    assert sum(a["credit_usd"] for a in ACC.list_accounts()) == pytest.approx(5.0)


def test_key_limit_holds_under_concurrent_creation(monkeypatch):
    monkeypatch.setattr(ACC, "MAX_ACTIVE_KEYS", 3); acct = ACC.create_account("a@b.co", PW)

    def make(i):
        try:
            ACC.create_key(acct, f"k{i}"); return 1
        except ACC.AccountError:
            return 0
    assert sum(together(8, make)) == 3


def test_a_failed_write_leaves_nothing():
    with pytest.raises(RuntimeError):
        with B.DB.write() as c:
            c.execute("INSERT INTO settings (scope, name, value) VALUES ('', 'memory-cap', '5')")
            raise RuntimeError
    assert B.show_settings()["memory-cap"]["from"] == "default"


def test_text_the_database_cannot_store_is_refused_not_a_crash():
    c, h = TestClient(A.app), {"Authorization": "Bearer own-key"}
    for bad, asked in (("a\0b", 200), ("\ud800", 400)):
        r = c.post("/v1/memory/record", content=json.dumps({"key": "k", "value": bad, "source": "tool"}), headers=h)
        assert r.status_code == 400 and "records.0.value" in r.json()["error"]["message"]
        r = c.post("/v1/memory/current", content=json.dumps({"keys": [bad]}), headers=h)
        assert r.status_code == asked and (asked == 400 or r.json()["facts"][0]["decision"] == "unknown")
    assert c.post("/v1/memory/record", content='{"key":"k","value":"v","source":"tool","step":NaN}', headers=h).status_code == 400


@pytest.mark.parametrize("bad", ["mysql://u:s3cret@h/db", "postgresql://u:s3cret@h:notaport/db?nope=1", "s3cret"])
def test_a_bad_url_is_refused_without_showing_it(monkeypatch, bad):
    monkeypatch.setenv("DATABASE_URL", bad)
    with pytest.raises(RuntimeError) as e:
        with TestClient(A.app):
            pass
    assert "s3cret" not in str(e.value) and "DATABASE_URL" in str(e.value)


def test_an_unreachable_database_gives_503_and_no_details(monkeypatch, caplog):
    monkeypatch.setattr(DBL, "WAIT_SECONDS", 1); monkeypatch.setattr(DBL, "RECONNECT_SECONDS", 1)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/db")
    c = TestClient(A.app)
    r = c.get("/v1/models", headers={"Authorization": "Bearer lim_x"})
    assert r.status_code == 503 and r.headers["Retry-After"] and "s3cret" not in r.text + caplog.text and "127.0.0.1" not in r.text
    assert c.get("/health").status_code == 200
    ready = c.get("/ready")
    assert ready.status_code == 503 and ready.json()["database"] == "unreachable"


@postgres
def test_a_dropped_connection_is_replaced():
    B.create_key("k", 1.0)
    with B.DB.read() as c:
        c.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE pid <> pg_backend_pid() AND datname = current_database()")
    with pytest.raises(DBL.Unavailable):
        with B.DB.read() as c:
            c.execute("SELECT pg_terminate_backend(pg_backend_pid())")
    assert [k["name"] for k in B.list_keys()] == ["k"]


@postgres
def test_copy_memory_is_repeatable_and_keeps_order(tmp_path, monkeypatch):
    src = tmp_path / "old.db"
    monkeypatch.delenv("DATABASE_URL")
    old = MEM.Memory(str(src))
    rows = [dict(key="k", value=v, source=s) for v, s in (("a", "tool"), ("b", "tool"), ("b", "tool"), ("c", "agent"))]
    old.record("o1", MEM.RecordBatch(records=rows)); old.record("o2", MEM.RecordBatch(records=rows[:1]))
    want = [r["value"] for r in old.history("o1", "default", "k")]
    monkeypatch.undo()
    before = sqlite3.connect(src).execute("SELECT * FROM records").fetchall()
    assert CM.copy(str(src), dry_run=True)["would_copy"] == 5 and A._mem().count("o1") == 0
    assert CM.copy(str(src))["copied"] == 5
    again = CM.copy(str(src))
    assert again["copied"] == 0 and again["already_copied"] == 5                         # the two identical rows are both kept
    m = A._mem()
    assert [r["value"] for r in m.history("o1", "default", "k")] == want and m.count("o2") == 1
    assert m.current("o1", "default", "k")["decision"] == "check"
    assert sqlite3.connect(src).execute("SELECT * FROM records").fetchall() == before
    # once Postgres holds newer facts for a key, older ones may not be added behind them
    m.record("o2", MEM.RecordBatch(records=rows[:1]))
    assert CM.copy(str(src))["copied"] == 0                                              # nothing new in the file: fine
    monkeypatch.delenv("DATABASE_URL"); old.record("o2", MEM.RecordBatch(records=rows[3:])); monkeypatch.undo()
    with pytest.raises(CM.CopyError):
        CM.copy(str(src))
    assert m.count("o2") == 2
