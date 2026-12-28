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
Memory (/v1/memory/*) has settings an admin can change on a running server, for every key or for one (`admin set`,
`admin reset`, `admin settings`); see SETTINGS below. The environment only gives their starting values.
Keys in LIMINAL_API_KEYS stay unmetered (your own use, or a gateway that bills its customers itself).

A key made with the admin CLI has its own balance. A key that belongs to a web-app account (liminal_api/accounts.py)
spends the account's balance instead: `keys.account_id` is set and `keys.credit_usd` is unused (0).
"""
from __future__ import annotations

import hashlib, math, os, secrets, sqlite3, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def _price(name: str, default: float) -> float:
    return float(os.environ.get(name, default)) / 1000.0


def billing_on() -> bool:
    return os.environ.get("LIMINAL_BILLING", "").lower() in ("1", "true", "yes", "on")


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
    c.execute("CREATE TABLE IF NOT EXISTS accounts (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, "
              "password TEXT NOT NULL, credit_usd REAL NOT NULL DEFAULT 0 CHECK (credit_usd >= 0), created REAL NOT NULL)")
    c.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, account_id INTEGER NOT NULL "
              "REFERENCES accounts(id), created REAL NOT NULL, expires REAL NOT NULL)")
    # Columns added after the first release: account_id (owner), label (the name the owner sees; `name` stays the
    # unique admin name), hint (last 4 characters), mem_owner (the key's owner id in the memory store).
    _add_columns(c, "keys", {"account_id": "INTEGER", "label": "TEXT", "hint": "TEXT", "mem_owner": "TEXT"})
    _add_columns(c, "usage", {"request_id": "TEXT"})
    c.execute("CREATE INDEX IF NOT EXISTS keys_account ON keys(account_id)")
    # Admin settings: scope is a key_hash, or '' for the whole server.
    c.execute("CREATE TABLE IF NOT EXISTS settings (scope TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, "
              "PRIMARY KEY (scope, name))")
    return c


def _add_columns(c: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    have = {row[1] for row in c.execute(f"PRAGMA table_info({table})")}
    for name, kind in columns.items():
        if name not in have:
            try:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            except sqlite3.OperationalError as e:   # another thread or process added it first
                if "duplicate column" not in str(e):
                    raise


# The balance a key spends: its account's when it has one, else its own.
_BALANCE = "COALESCE((SELECT a.credit_usd FROM accounts a WHERE a.id = keys.account_id), keys.credit_usd)"


def _add_credit(c: sqlite3.Connection, key_hash: str, amount: float) -> None:
    acct = c.execute("SELECT account_id FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()[0]
    if acct is not None:
        c.execute("UPDATE accounts SET credit_usd = credit_usd + ? WHERE id = ?", (amount, acct))
    else:
        c.execute("UPDATE keys SET credit_usd = credit_usd + ? WHERE key_hash = ?", (amount, key_hash))


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_key(name: str, credit: float) -> str:
    key = "lim_" + secrets.token_urlsafe(32)
    with _LOCK, _conn() as c:
        c.execute("INSERT INTO keys (key_hash, name, credit_usd, active, created, hint) VALUES (?,?,?,1,?,?)",
                  (hash_key(key), name, float(credit), time.time(), key[-4:]))
    return key


def top_up(name: str, amount: float) -> float:
    """Add credit to a key's balance (its account's, when it belongs to one)."""
    with _LOCK, _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT key_hash FROM keys WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        _add_credit(c, row[0], float(amount))
        return c.execute(f"SELECT {_BALANCE} FROM keys WHERE name = ?", (name,)).fetchone()[0]


def set_active(name: str, active: bool) -> None:
    with _LOCK, _conn() as c:
        if c.execute("UPDATE keys SET active = ? WHERE name = ?", (int(active), name)).rowcount == 0:
            raise KeyError(name)


def lookup(key: str) -> dict | None:
    with _conn() as c:
        row = c.execute(f"SELECT name, {_BALANCE}, active FROM keys WHERE key_hash = ?", (hash_key(key),)).fetchone()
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


# --- memory settings an admin can change while the server runs --------------------------------------------------------
def _cap(v: str) -> int | None:
    if v == "off":
        return None
    if not v.isascii() or not v.isdigit() or int(v) < 1:
        raise ValueError("a whole number of records (1 or more), or off")
    return int(v)


def _switch(v: str) -> bool:
    if v not in ("on", "off"):
        raise ValueError("on or off")
    return v == "on"


def _usd(v: str) -> float:
    try:
        x = float(v)
    except ValueError:
        x = -1.0
    if not (math.isfinite(x) and x >= 0):
        raise ValueError("a price in USD per 1,000 (0 or more)")
    return x


# name: (environment variable, default, parser)
SETTINGS = {
    "memory-cap": ("LIMINAL_MEMORY_CAP", "100000", _cap),                                # records one key may hold
    "memory-billing": ("LIMINAL_MEMORY_BILLING", "on", _switch),
    "memory-record-price": ("LIMINAL_PRICE_MEMORY_RECORD_PER_1K", "0.01", _usd),         # per 1,000 records stored
    "memory-current-price": ("LIMINAL_PRICE_MEMORY_CURRENT_PER_1K", "0.10", _usd),       # per 1,000 facts asked for
}


def _parse(name: str, value: str):
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name}; choose from {', '.join(SETTINGS)}")
    try:
        return SETTINGS[name][2](value.strip().lower())
    except ValueError as e:
        raise ValueError(f"{name} must be {e}") from None


def _scope(c: sqlite3.Connection, key_name: str | None) -> str:
    if key_name is None:
        return ""
    row = c.execute("SELECT key_hash FROM keys WHERE name = ?", (key_name,)).fetchone()
    if row is None:
        raise KeyError(key_name)
    return row[0]


def set_setting(name: str, value: str, key_name: str | None = None) -> None:
    """For one key, or for every key without its own value. Takes effect on the next request."""
    _parse(name, value)
    with _LOCK, _conn() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES (?,?,?)", (_scope(c, key_name), name, value.strip().lower()))


def reset_setting(name: str, key_name: str | None = None) -> None:
    """Back to the server's value (for a key), or to the environment's (for the server)."""
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name}; choose from {', '.join(SETTINGS)}")
    with _LOCK, _conn() as c:
        c.execute("DELETE FROM settings WHERE scope = ? AND name = ?", (_scope(c, key_name), name))


def _settings(c: sqlite3.Connection, scope: str) -> dict[str, tuple[str, str]]:
    """name -> (value, where it comes from). A key's own value wins, then the server's, then the environment's."""
    out = {n: (os.environ[env], "environment") if os.environ.get(env) else (default, "default")
           for n, (env, default, _) in SETTINGS.items()}
    for where, source in (("", "server"), (scope, "key")) if scope else (("", "server"),):
        out.update({n: (v, source) for n, v in c.execute("SELECT name, value FROM settings WHERE scope = ?", (where,))
                    if n in SETTINGS})
    return out


def show_settings(key_name: str | None = None) -> dict:
    with _conn() as c:
        return {n: {"value": v, "from": src} for n, (v, src) in _settings(c, _scope(c, key_name)).items()}


def memory_terms(key_hash: str) -> dict:
    """What a prepaid key may store, and what it pays per record stored and per fact asked for (USD)."""
    with _conn() as c:
        s = {n: _parse(n, v) for n, (v, _) in _settings(c, key_hash).items()}
    on = s["memory-billing"]
    return {"max_records": s["memory-cap"], "record_usd": s["memory-record-price"] / 1000 if on else 0.0,
            "current_usd": s["memory-current-price"] / 1000 if on else 0.0}


for _n, (_env, _default, _) in SETTINGS.items():     # a bad value stops the server at start, not at a request
    _parse(_n, os.environ.get(_env) or _default)


def can_afford(key_hash: str, amount: float) -> bool:
    with _conn() as c:
        row = c.execute(f"SELECT {_BALANCE}, active FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
    return bool(row) and bool(row[1]) and row[0] >= amount


def charge(key_hash: str, model: str, amount: float, upstream_cost: float, documents: int, verify: bool, byok: bool,
           request_id: str = "") -> float:
    """Deduct (never below zero) and log; returns the remaining balance."""
    with _LOCK, _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        bal = c.execute(f"SELECT {_BALANCE} FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()[0]
        take = min(bal, amount)  # a markup above the estimate can exceed the balance by a fraction of a cent
        _add_credit(c, key_hash, -take)
        c.execute("INSERT INTO usage (ts, key_hash, model, documents, verify, byok, upstream_cost_usd, charged_usd, "
                  "request_id) VALUES (?,?,?,?,?,?,?,?,?)",
                  (time.time(), key_hash, model, documents, int(verify), int(byok), upstream_cost, take, request_id[:64]))
        c.execute("COMMIT")
        return bal - take


def usage(key_hash: str, since: float = 0.0) -> dict:
    with _conn() as c:
        rows = c.execute("SELECT model, COUNT(*), SUM(documents), SUM(upstream_cost_usd), SUM(charged_usd) FROM usage "
                         "WHERE key_hash = ? AND ts >= ? GROUP BY model", (key_hash, since)).fetchall()
        bal = c.execute(f"SELECT {_BALANCE} FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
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
                for n, cr, a in c.execute(f"SELECT name, {_BALANCE}, active FROM keys ORDER BY created")]
