"""Prepaid credits, bring-your-own-key and a usage log for the LIMINAL API (Postgres or SQLite: liminal_api/db.py).

Keys created here are stored hashed; each has a credit balance in USD. A call is priced BEFORE any upstream LLM
call is made; if the balance cannot cover it the API answers 402 and spends nothing. After the call the exact charge
is deducted atomically and logged.

    python -m liminal_api.admin create-key --name acme --credit 5
    python -m liminal_api.admin top-up --name acme --amount 20
    python -m liminal_api.admin list | usage --name acme

Environment (USD):
  LIMINAL_DB                      SQLite file when DATABASE_URL is not set (default data/liminal.db)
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

import hashlib, math, os, secrets, time
from pathlib import Path

from liminal_api import db as DBL
from liminal_api import geo

ROOT = Path(__file__).resolve().parents[1]


def _price(name: str, default: float) -> float:
    return float(os.environ.get(name, default)) / 1000.0


def billing_on() -> bool:
    return os.environ.get("LIMINAL_BILLING", "").lower() in ("1", "true", "yes", "on")


def db_path() -> Path:
    return Path(os.environ.get("LIMINAL_DB", str(ROOT / "data" / "liminal.db")))


def _setup(c: DBL.Conn) -> None:
    c.create("CREATE TABLE IF NOT EXISTS keys (key_hash TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
             "credit_usd REAL NOT NULL CHECK (credit_usd >= 0), active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL)")
    c.create("CREATE TABLE IF NOT EXISTS usage (" + ("id INTEGER PRIMARY KEY AUTOINCREMENT, " if c.pg else "") +
             "ts REAL NOT NULL, key_hash TEXT NOT NULL, model TEXT NOT NULL, "
             "documents INTEGER NOT NULL, verify INTEGER NOT NULL, byok INTEGER NOT NULL, upstream_cost_usd REAL NOT NULL, "
             "charged_usd REAL NOT NULL)")
    c.create("CREATE INDEX IF NOT EXISTS usage_key_ts ON usage(key_hash, ts)")
    c.create("CREATE INDEX IF NOT EXISTS usage_ts ON usage(ts)")
    c.create("CREATE TABLE IF NOT EXISTS accounts (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, "
             "password TEXT NOT NULL, credit_usd REAL NOT NULL DEFAULT 0 CHECK (credit_usd >= 0), created REAL NOT NULL)")
    c.create("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, account_id BIGINT NOT NULL "
             "REFERENCES accounts(id), created REAL NOT NULL, expires REAL NOT NULL)")
    # Columns added after the first release: account_id (owner), label (the name the owner sees; `name` stays the
    # unique admin name), hint (last 4 characters), mem_owner (the key's owner id in the memory store).
    c.add_columns("keys", {"account_id": "BIGINT", "label": "TEXT", "hint": "TEXT", "mem_owner": "TEXT"})
    c.add_columns("usage", {"request_id": "TEXT"})
    c.create("CREATE INDEX IF NOT EXISTS keys_account ON keys(account_id)")
    # Admin settings: scope is a key_hash, or '' for the whole server.
    c.create("CREATE TABLE IF NOT EXISTS settings (scope TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, "
             "PRIMARY KEY (scope, name))")
    # must_change: the password was handed out, so its owner has to replace it. admin_seen: already known as an admin.
    c.add_columns("accounts", {"must_change": "INTEGER NOT NULL DEFAULT 0", "admin_seen": "INTEGER NOT NULL DEFAULT 0"})
    c.create("CREATE TABLE IF NOT EXISTS admin_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, who TEXT NOT NULL, "
             "action TEXT NOT NULL, target TEXT NOT NULL, old_value TEXT, new_value TEXT)")
    # country: where the customer is (accounts, keys without one) or where the call came from (usage; '' = not known).
    # n_trust, n_check, n_unknown: how many answers of the call had each label; NULL = not counted.
    c.add_columns("accounts", {"country": "TEXT"})
    c.add_columns("keys", {"country": "TEXT"})
    c.add_columns("usage", {"country": "TEXT", "n_trust": "INTEGER", "n_check": "INTEGER", "n_unknown": "INTEGER"})
    c.create("CREATE TABLE IF NOT EXISTS evals (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, who TEXT NOT NULL, suite TEXT NOT NULL, "
             "version TEXT NOT NULL, total INTEGER NOT NULL, correct INTEGER NOT NULL, trusted INTEGER NOT NULL, trusted_wrong INTEGER NOT NULL, "
             "seconds REAL NOT NULL, cost_usd REAL NOT NULL, misses TEXT NOT NULL)")
    # At most one open request for credit per account; adding credit or dismissing it removes the row.
    c.create("CREATE TABLE IF NOT EXISTS credit_requests (account_id BIGINT PRIMARY KEY REFERENCES accounts(id), "
             "amount_usd REAL NOT NULL, note TEXT NOT NULL, ts REAL NOT NULL)")


DB = DBL.Store(db_path, _setup)


# The balance a key spends: its account's when it has one, else its own.
_BALANCE = "COALESCE((SELECT a.credit_usd FROM accounts a WHERE a.id = keys.account_id), keys.credit_usd)"


def _lock_balance(c: DBL.Conn, key_hash: str) -> tuple[float, int | None]:
    """(balance, account id) of a key, held until this transaction ends. Always the key's row first, then the account's."""
    own, acct = c.execute("SELECT credit_usd, account_id FROM keys WHERE key_hash = ?" + c.for_update, (key_hash,)).fetchone()
    if acct is None:
        return own, None
    return c.execute("SELECT credit_usd FROM accounts WHERE id = ?" + c.for_update, (acct,)).fetchone()[0], acct


def close_credit_request(c: DBL.Conn, acct: int) -> bool:
    return c.execute("DELETE FROM credit_requests WHERE account_id = ? RETURNING account_id", (acct,)).fetchone() is not None


def _add_credit(c: DBL.Conn, key_hash: str, acct: int | None, amount: float) -> None:
    if acct is not None:
        c.execute("UPDATE accounts SET credit_usd = credit_usd + ? WHERE id = ?", (amount, acct))
    else:
        c.execute("UPDATE keys SET credit_usd = credit_usd + ? WHERE key_hash = ?", (amount, key_hash))


# --- change log: every admin change, saved in the same transaction as the change itself -------------------------------
CLI = "command line"


def log_change(c: DBL.Conn, who: str, action: str, target: str, old=None, new=None) -> None:
    """Never pass a key or a password here."""
    c.execute("INSERT INTO admin_log (ts, who, action, target, old_value, new_value) VALUES (?,?,?,?,?,?)",
              (time.time(), who, action, target, None if old is None else str(old), None if new is None else str(new)))


def _money(x: float) -> str:
    return f"${x:.6f}".rstrip("0").rstrip(".")


def changes(before: int | None = None, limit: int = 50) -> dict:
    """Newest first. `next` is the `before` value of the following page (None on the last)."""
    with DB.read() as c:
        rows = c.execute("SELECT id, ts, who, action, target, old_value, new_value FROM admin_log "
                         + ("WHERE id < ? " if before is not None else "") + "ORDER BY id DESC LIMIT ?",
                         (*([before] if before is not None else []), limit + 1)).fetchall()
    out = [dict(zip(("id", "ts", "who", "action", "target", "old", "new"), r)) for r in rows[:limit]]
    return {"changes": out, "next": out[-1]["id"] if len(rows) > limit else None}


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def memory_owner(key: str) -> str:
    """The id a key's records have in the memory store (the same as Memory.owner)."""
    return hashlib.sha256(("liminal-memory|" + (key or "")).encode()).hexdigest()[:24]


def create_key(name: str, credit: float, by: str = CLI, country: str | None = None) -> str:
    country = geo.code(country)
    key = "lim_" + secrets.token_urlsafe(32)
    with DB.write() as c:
        if c.execute("INSERT INTO keys (key_hash, name, credit_usd, active, created, hint, mem_owner, country) VALUES (?,?,?,1,?,?,?,?) "
                     "ON CONFLICT (name) DO NOTHING RETURNING name",
                     (hash_key(key), name, float(credit), time.time(), key[-4:], memory_owner(key), country)).fetchone() is None:
            raise ValueError(f"there is already a key named {name}")
        log_change(c, by, "create key", name, None, f"{_money(float(credit))} credit")
    return key


def top_up(name: str, amount: float, by: str = CLI) -> float:
    """Add credit to a key's balance (its account's, when it belongs to one)."""
    with DB.write() as c:
        key_hash = _scope(c, name)
        balance, acct = _lock_balance(c, key_hash)
        if balance + float(amount) < 0:
            raise ValueError(f"the balance is {_money(balance)}; it cannot go below zero")
        _add_credit(c, key_hash, acct, float(amount))
        if acct is not None and amount > 0:
            close_credit_request(c, acct)
        log_change(c, by, "top up key", name, _money(balance), _money(balance + float(amount)))
        return balance + float(amount)


def set_country(name: str, country: str | None, by: str = CLI) -> str | None:
    """Where the customer behind a key is. A key that belongs to an account has its account's country."""
    country = geo.code(country)
    with DB.write() as c:
        row = c.execute("SELECT country, account_id FROM keys WHERE name = ?" + c.for_update, (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        if row[1] is not None:
            raise ValueError("this key belongs to an account; set the account's country")
        if row[0] != country:
            c.execute("UPDATE keys SET country = ? WHERE name = ?", (country, name))
            log_change(c, by, "set country", name, row[0], country)
    return country


def set_active(name: str, active: bool, by: str = CLI) -> None:
    with DB.write() as c:
        row = c.execute("SELECT active FROM keys WHERE name = ?" + c.for_update, (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        if bool(row[0]) != active:
            c.execute("UPDATE keys SET active = ? WHERE name = ?", (int(active), name))
            log_change(c, by, "enable key" if active else "disable key", name, *(("off", "on") if active else ("on", "off")))


def lookup(key: str) -> dict | None:
    with DB.read() as c:
        row = c.execute(f"SELECT name, {_BALANCE}, active, mem_owner FROM keys WHERE key_hash = ?", (hash_key(key),)).fetchone()
        if row and row[3] is None:       # a key made before this column: only the key itself tells its memory's owner id
            c.execute("UPDATE keys SET mem_owner = ? WHERE key_hash = ?", (memory_owner(key), hash_key(key)))
    return {"name": row[0], "credit_usd": row[1], "active": bool(row[2]), "key_hash": hash_key(key)} if row else None


def price(model: str, documents: int = 0, verify: bool = False, byok: bool = False) -> float:
    """The charge for a call, known before it runs."""
    if model in ("liminal/decide", "liminal/decide-1", "liminal/decide-2", "liminal/decide-many"):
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
    "memory-current-price": ("LIMINAL_PRICE_MEMORY_CURRENT_PER_1K", "0.05", _usd),       # per 1,000 facts asked for
}


def _parse(name: str, value: str):
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name}; choose from {', '.join(SETTINGS)}")
    try:
        return SETTINGS[name][2](value.strip().lower())
    except ValueError as e:
        raise ValueError(f"{name} must be {e}") from None


def _scope(c: DBL.Conn, key_name: str | None) -> str:
    if key_name is None:
        return ""
    row = c.execute("SELECT key_hash FROM keys WHERE name = ?", (key_name,)).fetchone()
    if row is None:
        raise KeyError(key_name)
    return row[0]


def _own_value(c: DBL.Conn, scope: str, name: str) -> str | None:
    row = c.execute("SELECT value FROM settings WHERE scope = ? AND name = ?", (scope, name)).fetchone()
    return row[0] if row else None


def set_setting(name: str, value: str, key_name: str | None = None, by: str = CLI) -> None:
    """For one key, or for every key without its own value. Takes effect on the next request."""
    _parse(name, value)
    value = value.strip().lower()
    with DB.write() as c:
        scope = _scope(c, key_name)
        c.lock(f"setting|{scope}|{name}")
        old = _own_value(c, scope, name)
        if old != value:
            c.execute("INSERT INTO settings (scope, name, value) VALUES (?,?,?) "
                      "ON CONFLICT (scope, name) DO UPDATE SET value = excluded.value", (scope, name, value))
            log_change(c, by, f"set {name}", key_name or "server", old or "not set", value)


def reset_setting(name: str, key_name: str | None = None, by: str = CLI) -> None:
    """Back to the server's value (for a key), or to the environment's (for the server)."""
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name}; choose from {', '.join(SETTINGS)}")
    with DB.write() as c:
        scope = _scope(c, key_name)
        c.lock(f"setting|{scope}|{name}")
        old = _own_value(c, scope, name)
        if old is not None:
            c.execute("DELETE FROM settings WHERE scope = ? AND name = ?", (scope, name))
            log_change(c, by, f"reset {name}", key_name or "server", old, "not set")


def _settings(c: DBL.Conn, scope: str) -> dict[str, tuple[str, str]]:
    """name -> (value, where it comes from). A key's own value wins, then the server's, then the environment's."""
    out = {n: (os.environ[env], "environment") if os.environ.get(env) else (default, "default")
           for n, (env, default, _) in SETTINGS.items()}
    rows = c.execute("SELECT scope, name, value FROM settings WHERE scope IN ('', ?) ORDER BY scope", (scope,))
    out.update({n: (v, "key" if s else "server") for s, n, v in rows if n in SETTINGS})     # '' sorts before any key
    return out


def show_settings(key_name: str | None = None) -> dict:
    with DB.read() as c:
        return {n: {"value": v, "from": src} for n, (v, src) in _settings(c, _scope(c, key_name)).items()}


def memory_terms(key_hash: str) -> dict:
    """What a prepaid key may store, and what it pays per record stored and per fact asked for (USD)."""
    with DB.read() as c:
        s = {n: _parse(n, v) for n, (v, _) in _settings(c, key_hash).items()}
    on = s["memory-billing"]
    return {"max_records": s["memory-cap"], "record_usd": s["memory-record-price"] / 1000 if on else 0.0,
            "current_usd": s["memory-current-price"] / 1000 if on else 0.0}


for _n, (_env, _default, _) in SETTINGS.items():     # a bad value stops the server at start, not at a request
    _parse(_n, os.environ.get(_env) or _default)


def can_afford(key_hash: str, amount: float) -> bool:
    with DB.read() as c:
        row = c.execute(f"SELECT {_BALANCE}, active FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
    return bool(row) and bool(row[1]) and row[0] >= amount


def charge(key_hash: str, model: str, amount: float, upstream_cost: float, documents: int, verify: bool, byok: bool,
           request_id: str = "", country: str = "", labels: dict | None = None) -> float:
    """Deduct (never below zero) and log; returns the remaining balance. `labels`: how many answers were trust, check, unknown."""
    n = [None] * 3 if labels is None else [int(labels.get(x, 0)) for x in ("trust", "check", "unknown")]
    with DB.write() as c:
        bal, acct = _lock_balance(c, key_hash)
        take = min(bal, amount)  # a markup above the estimate can exceed the balance by a fraction of a cent
        _add_credit(c, key_hash, acct, -take)
        c.execute("INSERT INTO usage (ts, key_hash, model, documents, verify, byok, upstream_cost_usd, charged_usd, "
                  "request_id, country, n_trust, n_check, n_unknown) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (time.time(), key_hash, model, documents, int(verify), int(byok), upstream_cost, take, request_id[:64], country, *n))
        return bal - take


def usage(key_hash: str, since: float = 0.0) -> dict:
    with DB.read() as c:
        rows = c.execute("SELECT model, COUNT(*), SUM(documents), SUM(upstream_cost_usd), SUM(charged_usd) FROM usage "
                         "WHERE key_hash = ? AND ts >= ? GROUP BY model", (key_hash, since)).fetchall()
        bal = c.execute(f"SELECT {_BALANCE} FROM keys WHERE key_hash = ?", (key_hash,)).fetchone()
    return {"credit_remaining_usd": round(bal[0], 6) if bal else None,
            "by_model": {m: {"requests": n, "documents": d or 0, "charged_usd": round(ch or 0, 6)} for m, n, d, up, ch in rows}}


def admin_usage(name: str) -> dict:
    with DB.read() as c:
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


# Where a call counts: the customer's own country, or the country the call came from. '' = not known.
_PLACE = {"customer": "COALESCE(CASE WHEN a.id IS NULL THEN k.country ELSE a.country END, '')", "request": "COALESCE(u.country, '')"}
_CALLS = "FROM usage u JOIN keys k ON k.key_hash = u.key_hash LEFT JOIN accounts a ON a.id = k.account_id WHERE u.ts >= ?"


def overview(days: int = 30, top: int = 10, country: str | None = None, by: str = "customer") -> dict:
    """The whole server for the admin page: the last `days` days (UTC, no gaps), and the customers who called in them.

    A customer is an account, or a key without one. `low`: no credit left, or less than the last 7 days cost.
    `country` ('' = not known) keeps only the calls that count for it under `by`; `countries` and the totals of accounts, keys
    and credit are always of the whole server."""
    today = math.floor(time.time() / 86400)
    since, week = (today - days + 1) * 86400, (today - 6) * 86400
    with DB.read() as c:
        day = "CAST(FLOOR(u.ts / 86400) AS INTEGER)" if c.pg else "CAST(u.ts / 86400 AS INTEGER)"
        calls, args = _CALLS + (f" AND {_PLACE[by]} = ?" if country is not None else ""), (since, *([country] if country is not None else []))
        daily = {d: (n, ch, up) for d, n, ch, up in c.execute(
            f"SELECT {day} d, COUNT(*), SUM(u.charged_usd), SUM(u.upstream_cost_usd) {calls} GROUP BY d", args).fetchall()}
        models = c.execute(f"SELECT u.model, COUNT(*), SUM(u.documents), SUM(u.charged_usd) {calls} GROUP BY u.model", args).fetchall()
        places = {b: c.execute(f"SELECT {p} p, COUNT(*), COUNT(DISTINCT COALESCE('a' || CAST(a.id AS TEXT), k.key_hash)), SUM(u.charged_usd) {_CALLS} "
                               "GROUP BY p ORDER BY 2 DESC, 1", (since,)).fetchall() for b, p in _PLACE.items()}
        who = c.execute(
            "SELECT a.email, CASE WHEN a.id IS NULL THEN k.name END, MAX(COALESCE(a.credit_usd, k.credit_usd)), COUNT(*), SUM(u.charged_usd), "
            "SUM(CASE WHEN u.ts >= ? THEN 1 ELSE 0 END), "
            f"MAX({_PLACE['customer']}) {calls} GROUP BY a.email, CASE WHEN a.id IS NULL THEN k.name END", (week, *args)).fetchall()
        # what a customer spends in a week says how long the credit lasts, so it is never filtered by country
        spent = {(e, k): ch for e, k, ch in c.execute(f"SELECT a.email, CASE WHEN a.id IS NULL THEN k.name END, SUM(u.charged_usd) {_CALLS} "
                                                      "GROUP BY a.email, CASE WHEN a.id IS NULL THEN k.name END", (week,)).fetchall()}
        accounts, held = c.execute("SELECT COUNT(*), COALESCE(SUM(credit_usd), 0) FROM accounts").fetchone()
        active, own = c.execute("SELECT COUNT(*), COALESCE(SUM(CASE WHEN account_id IS NULL THEN credit_usd ELSE 0 END), 0) "
                                "FROM keys WHERE active = 1").fetchone()
    customers = [{"name": email or key, "account": email is not None, "credit_usd": round(cr, 6), "requests": n, "charged_usd": round(ch, 6),
                  "charged_7d_usd": round(spent.get((email, key), 0), 6), "low": cr <= 0 or cr < spent.get((email, key), 0),
                  "country": cc or None} for email, key, cr, n, ch, _, cc in who]
    customers.sort(key=lambda x: (not x["low"], -x["charged_usd"], x["name"]))
    return {"daily": [{"date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)), "requests": daily.get(d, (0, 0, 0))[0],
                       "charged_usd": round(daily.get(d, (0, 0, 0))[1], 6)} for d in range(today - days + 1, today + 1)],
            "upstream_cost_usd": round(sum(v[2] for v in daily.values()), 6),
            "by_model": {m: {"requests": n, "documents": d or 0, "charged_usd": round(ch or 0, 6)} for m, n, d, ch in models},
            "customers": customers[:top], "customers_total": len(customers), "customers_7d": sum(1 for r in who if r[5]),
            "accounts": accounts, "active_keys": active, "credit_held_usd": round(held + own, 6),
            "countries": {b: [{"country": cc or None, "requests": n, "customers": k, "charged_usd": round(ch, 6)} for cc, n, k, ch in rows]
                          for b, rows in places.items()}, "locates_requests": geo.on()}


def trust_by_day(days: int = 30) -> dict:
    """How answers to charged calls were labelled: per day (UTC, no gaps) and per model. Calls from before labels were counted are left out."""
    today = math.floor(time.time() / 86400)
    names, since = ("trust", "check", "unknown"), (today - days + 1) * 86400
    sums = "SUM(n_trust), SUM(n_check), SUM(n_unknown) FROM usage WHERE ts >= ? AND n_trust IS NOT NULL"
    with DB.read() as c:
        day = "CAST(FLOOR(ts / 86400) AS INTEGER)" if c.pg else "CAST(ts / 86400 AS INTEGER)"
        daily = {r[0]: r[1:] for r in c.execute(f"SELECT {day} d, {sums} GROUP BY d", (since,)).fetchall()}
        models = c.execute(f"SELECT model, {sums} GROUP BY model ORDER BY model", (since,)).fetchall()
    return {"daily": [{"date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)), **dict(zip(names, daily.get(d, (0, 0, 0))))}
                      for d in range(today - days + 1, today + 1)],
            "by_model": {m: dict(zip(names, n)) for m, *n in models}}


def like(text: str) -> str:
    """A LIKE pattern (with ESCAPE '!') for rows that contain `text`."""
    return "%" + text.strip().lower().replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"


def find_keys(search: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
    """Every key on the server for the admin page, newest first. `mem_owner` is for counting records; do not show it."""
    email = "(SELECT a.email FROM accounts a WHERE a.id = keys.account_id)"
    per_key = "FROM usage u WHERE u.key_hash = keys.key_hash"
    with DB.read() as c:
        rows = c.execute(
            f"SELECT name, label, hint, {email}, active, created, {_BALANCE}, mem_owner, (SELECT COUNT(*) {per_key}), "
            f"(SELECT COALESCE(SUM(u.charged_usd), 0) {per_key}), (SELECT MAX(u.ts) {per_key}), "
            "(SELECT COUNT(*) FROM settings s WHERE s.scope = keys.key_hash), "
            "CASE WHEN account_id IS NULL THEN country ELSE (SELECT a.country FROM accounts a WHERE a.id = keys.account_id) END FROM keys "
            f"WHERE LOWER(name || ' ' || COALESCE(label, '') || ' ' || COALESCE({email}, '')) LIKE ? ESCAPE '!' "
            "ORDER BY created DESC, name LIMIT ? OFFSET ?", (like(search), limit, offset)).fetchall()
    return [{"name": n, "label": la, "hint": h, "account": e, "active": bool(a), "created": cr, "credit_usd": round(bal, 6),
             "mem_owner": mo, "requests": rq, "charged_usd": round(ch, 6), "last_used": last, "own_settings": own, "country": cc}
            for n, la, h, e, a, cr, bal, mo, rq, ch, last, own, cc in rows]


def list_keys() -> list[dict]:
    with DB.read() as c:
        return [{"name": n, "credit_usd": round(cr, 6), "active": bool(a)}
                for n, cr, a in c.execute(f"SELECT name, {_BALANCE}, active FROM keys ORDER BY created")]
