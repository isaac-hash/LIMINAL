"""Prepaid credits, bring-your-own-key and a usage log for the LIMINAL API (SQLite, one file).

Keys created here are stored hashed; each has a credit balance in USD. A call is priced BEFORE any upstream LLM
call is made; if the balance cannot cover it the API answers 402 and spends nothing. After the call the exact charge
is deducted atomically and logged.

    python -m liminal_api.admin create-key --name acme --credit 5
    python -m liminal_api.admin top-up --name acme --amount 20
    python -m liminal_api.admin list | usage --name acme

Environment (USD):
  LIMINAL_DB                      SQLite file (default data/liminal.db)
  LIMINAL_PRICE_DECIDE_PER_1K     per 1,000 decide calls (default 0.10)
  LIMINAL_PRICE_DOC_PER_1K        per 1,000 documents read, upstream LLM on us (default 0.10)
  LIMINAL_PRICE_DOC_BYOK_PER_1K   per 1,000 documents read with the caller's own upstream key (default 0.03)
  LIMINAL_PRICE_VERIFY_PER_1K     extra per 1,000 documents calls with verify, on our key (default 0.50; BYOK 0.03)
  LIMINAL_UPSTREAM_MARKUP         floor: never charge less than this x the upstream cost on our key (default 1.5)
Keys in LIMINAL_API_KEYS stay unmetered (your own use, or a gateway that bills its customers itself).
"""
from __future__ import annotations

import hashlib, os, secrets, sqlite3, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def _price(name: str, default: float) -> float:
    return float(os.environ.get(name, default)) / 1000.0


def db_path() -> Path:
    return Path(os.environ.get("LIMINAL_DB", str(ROOT / "data" / "liminal.db")))


def _conn() -> sqlite3.Connection:
    p = db_path(); p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, timeout=10, isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE IF NOT EXISTS keys (key_hash TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
              "credit_usd REAL NOT NULL CHECK (credit_usd >= 0), active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")
    c.execute("CREATE TABLE IF NOT EXISTS usage (ts REAL NOT NULL, key_hash TEXT NOT NULL, model TEXT NOT NULL, "
              "documents INTEGER NOT NULL, verify INTEGER NOT NULL, byok INTEGER NOT NULL, upstream_cost_usd REAL NOT NULL, "
              "charged_usd REAL NOT NULL)")
    c.execute("CREATE INDEX IF NOT EXISTS usage_key_ts ON usage(key_hash, ts)")
    return c


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_key(name: str, credit: float) -> str:
    key = "lim_" + secrets.token_urlsafe(32)
    with _LOCK, _conn() as c:
        c.execute("INSERT INTO keys VALUES (?,?,?,1,?)", (hash_key(key), name, float(credit), time.time()))
    return key


def top_up(name: str, amount: float) -> float:
    with _LOCK, _conn() as c:
        if c.execute("UPDATE keys SET credit_usd = credit_usd + ? WHERE name = ?", (float(amount), name)).rowcount == 0:
            raise KeyError(name)
        return c.execute("SELECT credit_usd FROM keys WHERE name = ?", (name,)).fetchone()[0]


def set_active(name: str, active: bool) -> None:
    with _LOCK, _conn() as c:
        if c.execute("UPDATE keys SET active = ? WHERE name = ?", (int(active), name)).rowcount == 0:
            raise KeyError(name)


def lookup(key: str) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT name, credit_usd, active FROM keys WHERE key_hash = ?", (hash_key(key),)).fetchone()
    return {"name": row[0], "credit_usd": row[1], "active": bool(row[2]), "key_hash": hash_key(key)} if row else None


def price(model: str, documents: int = 0, verify: bool = False, byok: bool = False) -> float:
    """The charge for a call, known before it runs."""
    if model in ("liminal/decide", "liminal/decide-1", "liminal/decide-2"):
        return _price("LIMINAL_PRICE_DECIDE_PER_1K", 0.10)
    per_doc = _price("LIMINAL_PRICE_DOC_BYOK_PER_1K", 0.03) if byok else _price("LIMINAL_PRICE_DOC_PER_1K", 0.10)
    extra = (_price("LIMINAL_PRICE_DOC_BYOK_PER_1K", 0.03) if byok else _price("LIMINAL_PRICE_VERIFY_PER_1K", 0.50)) if verify else 0.0
    return max(1, documents) * per_doc + extra


def final_charge(estimate: float, upstream_cost: float, byok: bool) -> float:
    """Never below the upstream cost x markup when the upstream LLM ran on our key."""
    if byok:
        return estimate
    return max(estimate, upstream_cost * float(os.environ.get("LIMINAL_UPSTREAM_MARKUP", "1.5")))


def can_afford(key_hash: str, amount: float) -> bool:
    with _conn() as c:
        row = c.execute("SELECT credit_usd, active FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
    return bool(row) and bool(row[1]) and row[0] >= amount


def charge(key_hash: str, model: str, amount: float, upstream_cost: float, documents: int, verify: bool, byok: bool) -> float:
    """Deduct (never below zero) and log; returns the remaining balance."""
    with _LOCK, _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        bal = c.execute("SELECT credit_usd FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()[0]
        take = min(bal, amount)  # a markup above the estimate can exceed the balance by a fraction of a cent
        c.execute("UPDATE keys SET credit_usd = credit_usd - ? WHERE key_hash = ?", (take, key_hash))
        c.execute("INSERT INTO usage VALUES (?,?,?,?,?,?,?,?)",
                  (time.time(), key_hash, model, documents, int(verify), int(byok), upstream_cost, take))
        c.execute("COMMIT")
        return bal - take


def usage(key_hash: str, since: float = 0.0) -> dict:
    with _conn() as c:
        rows = c.execute("SELECT model, COUNT(*), SUM(documents), SUM(upstream_cost_usd), SUM(charged_usd) FROM usage "
                         "WHERE key_hash = ? AND ts >= ? GROUP BY model", (key_hash, since)).fetchall()
        bal = c.execute("SELECT credit_usd FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
    return {"credit_remaining_usd": round(bal[0], 6) if bal else None,
            "by_model": {m: {"requests": n, "documents": d or 0, "charged_usd": round(ch or 0, 6)} for m, n, d, up, ch in rows}}


def admin_usage(name: str) -> dict:
    with _conn() as c:
        row = c.execute("SELECT key_hash FROM keys WHERE name = ?", (name,)).fetchone()
        if not row:
            raise KeyError(name)
        rows = c.execute("SELECT model, COUNT(*), SUM(documents), SUM(upstream_cost_usd), SUM(charged_usd) FROM usage "
                         "WHERE key_hash = ? GROUP BY model", (row[0],)).fetchall()
    out = usage(row[0])
    for m, n, d, up, ch in rows:
        out["by_model"][m]["upstream_cost_usd"] = round(up or 0, 6)
        out["by_model"][m]["margin_usd"] = round((ch or 0) - (up or 0), 6)
    return out


def list_keys() -> list[dict]:
    with _conn() as c:
        return [{"name": n, "credit_usd": round(cr, 6), "active": bool(a)}
                for n, cr, a in c.execute("SELECT name, credit_usd, active FROM keys ORDER BY created")]
