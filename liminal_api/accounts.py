"""Web-app accounts: email + password sign-in, sessions, and the API keys an account owns.

Same database as billing. An account has ONE balance shared by all its keys, so a new or replacement
key works at once and revoking a key strands no credit. Passwords are scrypt hashes; session tokens and API keys are
stored only as sha256. Emails are not verified (nothing sends mail yet), so never grant credit for signing up.
HTTP endpoints: liminal_api/account_routes.py. Operator commands: liminal_api/admin.py.
"""
from __future__ import annotations

import hashlib, hmac, math, re, secrets, time

from liminal_api import billing as B
from liminal_api.db import Conn
from liminal_api.memory import Memory

SESSION_SECONDS = 14 * 24 * 3600
MAX_ACTIVE_KEYS = 20
MIN_PASSWORD, MAX_PASSWORD = 10, 200
_N, _R, _P = 2 ** 14, 8, 5           # scrypt cost (OWASP's 16 MB setting)


class AccountError(Exception):
    """A refusal to show to the user. `status` is the HTTP status it maps to."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message); self.status = status


# --- passwords ------------------------------------------------------------------------------------------------------
def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, maxmem=64 * 1024 * 1024)


def _hash_password(password: str) -> str:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise AccountError(f"use a password of {MIN_PASSWORD} to {MAX_PASSWORD} characters")
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def _check_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)).hex(), digest)


_NOBODY = f"{'00' * 16}${'00' * 64}"   # checked when the email is unknown, so both cases take the same time


def _email(email: str) -> str:
    e = email.strip().lower()
    if len(e) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e):
        raise AccountError("enter a valid email address")
    return e


# --- accounts and sessions ------------------------------------------------------------------------------------------
def create_account(email: str, password: str, credit: float = 0.0) -> int:
    email, pw = _email(email), _hash_password(password)
    with B.DB.write() as c:
        row = c.execute("INSERT INTO accounts (email, password, credit_usd, created) VALUES (?,?,?,?) "
                        "ON CONFLICT (email) DO NOTHING RETURNING id", (email, pw, float(credit), time.time())).fetchone()
        if row is None:
            raise AccountError("an account with this email already exists; sign in instead", 409)
        return row[0]


def authenticate(email: str, password: str) -> int | None:
    with B.DB.read() as c:
        row = c.execute("SELECT id, password FROM accounts WHERE email = ?", (email.strip().lower(),)).fetchone()
    ok = _check_password(password[:MAX_PASSWORD + 1], row[1] if row else _NOBODY)
    return row[0] if row and ok else None


def set_password(email: str, password: str) -> None:
    pw = _hash_password(password)
    with B.DB.write() as c:
        acct = _id(c, email)
        c.execute("UPDATE accounts SET password = ? WHERE id = ?", (pw, acct))
        c.execute("DELETE FROM sessions WHERE account_id = ?", (acct,))


def top_up(email: str, amount: float) -> float:
    with B.DB.write() as c:
        acct = _id(c, email)
        c.execute("UPDATE accounts SET credit_usd = credit_usd + ? WHERE id = ?", (float(amount), acct))
        return c.execute("SELECT credit_usd FROM accounts WHERE id = ?", (acct,)).fetchone()[0]


def _id(c: Conn, email: str) -> int:
    row = c.execute("SELECT id FROM accounts WHERE email = ?", (email.strip().lower(),)).fetchone()
    if row is None:
        raise AccountError(f"no account for {email}", 404)
    return row[0]


def list_accounts() -> list[dict]:
    with B.DB.read() as c:
        return [{"email": e, "credit_usd": round(cr, 6), "active_keys": n} for e, cr, n in c.execute(
            "SELECT email, credit_usd, (SELECT COUNT(*) FROM keys WHERE account_id = accounts.id AND active = 1) "
            "FROM accounts ORDER BY created")]


def start_session(account_id: int) -> str:
    token, now = secrets.token_urlsafe(32), time.time()
    with B.DB.write() as c:
        c.execute("DELETE FROM sessions WHERE expires < ?", (now,))
        c.execute("INSERT INTO sessions (token_hash, account_id, created, expires) VALUES (?,?,?,?)", (B.hash_key(token), account_id, now, now + SESSION_SECONDS))
    return token


def session_account(token: str) -> dict | None:
    with B.DB.read() as c:
        row = c.execute("SELECT a.id, a.email FROM sessions s JOIN accounts a ON a.id = s.account_id "
                        "WHERE s.token_hash = ? AND s.expires > ?", (B.hash_key(token), time.time())).fetchone()
    return {"id": row[0], "email": row[1]} if row else None


def end_session(token: str) -> None:
    with B.DB.write() as c:
        c.execute("DELETE FROM sessions WHERE token_hash = ?", (B.hash_key(token),))


# --- keys (every query is limited to the account's own rows) --------------------------------------------------------
def _label(label: str) -> str:
    label = " ".join(label.split())
    if not 1 <= len(label) <= 60:
        raise AccountError("give the key a name of 1 to 60 characters")
    return label


def _room_for_key(c: Conn, account_id: int) -> None:
    c.execute("SELECT id FROM accounts WHERE id = ?" + c.for_update, (account_id,))   # one new key at a time
    n = c.execute("SELECT COUNT(*) FROM keys WHERE account_id = ? AND active = 1", (account_id,)).fetchone()[0]
    if n >= MAX_ACTIVE_KEYS:
        raise AccountError(f"an account can have {MAX_ACTIVE_KEYS} active keys; revoke one first", 409)


def list_keys(account_id: int) -> list[dict]:
    with B.DB.read() as c:
        rows = c.execute(
            "SELECT k.name, COALESCE(k.label, k.name), k.hint, k.active, k.created, MAX(u.ts), COUNT(u.ts), "
            "COALESCE(SUM(u.charged_usd), 0) FROM keys k LEFT JOIN usage u ON u.key_hash = k.key_hash "
            "WHERE k.account_id = ? GROUP BY k.key_hash ORDER BY k.active DESC, k.created DESC", (account_id,)).fetchall()
    return [{"id": i, "label": la, "hint": h, "active": bool(a), "created": cr, "last_used": last, "requests": n,
             "charged_usd": round(ch, 6)} for i, la, h, a, cr, last, n, ch in rows]


def create_key(account_id: int, label: str) -> dict:
    """The only time the key itself is available: it is returned here and stored hashed."""
    label, key, key_id = _label(label), "lim_" + secrets.token_urlsafe(32), f"a{account_id}-{secrets.token_hex(6)}"
    with B.DB.write() as c:
        _room_for_key(c, account_id)
        c.execute("INSERT INTO keys (key_hash, name, credit_usd, active, created, account_id, label, hint, mem_owner) "
                  "VALUES (?,?,0,1,?,?,?,?,?)",
                  (B.hash_key(key), key_id, time.time(), account_id, label, key[-4:], Memory.owner(key)))
    return {"id": key_id, "label": label, "key": key}


def claim_key(account_id: int, key: str) -> dict:
    """Move a key made with the admin CLI into the account (holding the key proves ownership), with its credit."""
    key = key.strip()
    with B.DB.write() as c:
        row = c.execute("SELECT name, credit_usd, active, account_id FROM keys WHERE key_hash = ?" + c.for_update,
                        (B.hash_key(key),)).fetchone()
        if row is None or not row[2]:
            raise AccountError("this is not an active prepaid key on this server", 404)
        if row[3] is not None:
            raise AccountError("this key already belongs to " + ("your account" if row[3] == account_id else "another account"), 409)
        _room_for_key(c, account_id)
        c.execute("UPDATE keys SET account_id = ?, credit_usd = 0, label = COALESCE(label, name), hint = ?, mem_owner = ? "
                  "WHERE key_hash = ?", (account_id, key[-4:], Memory.owner(key), B.hash_key(key)))
        c.execute("UPDATE accounts SET credit_usd = credit_usd + ? WHERE id = ?", (row[1], account_id))
    return {"id": row[0], "credit_moved_usd": round(row[1], 6)}


def rename_key(account_id: int, key_id: str, label: str) -> None:
    _update_key(account_id, key_id, "label", _label(label))


def revoke_key(account_id: int, key_id: str) -> None:
    _update_key(account_id, key_id, "active", 0)


def _update_key(account_id: int, key_id: str, column: str, value) -> None:
    with B.DB.write() as c:
        if c.execute(f"UPDATE keys SET {column} = ? WHERE name = ? AND account_id = ?", (value, key_id, account_id)).rowcount == 0:
            raise AccountError("no such key", 404)


def memory_owner(account_id: int, key_id: str) -> str:
    with B.DB.read() as c:
        row = c.execute("SELECT mem_owner FROM keys WHERE name = ? AND account_id = ?", (key_id, account_id)).fetchone()
    if row is None:
        raise AccountError("no such key", 404)
    return row[0]


# --- usage ----------------------------------------------------------------------------------------------------------
def usage(account_id: int, days: int = 30) -> dict:
    """Same shape as billing.usage, over all of the account's keys, plus the last `days` days (UTC, no gaps)."""
    today = math.floor(time.time() / 86400)
    with B.DB.read() as c:
        models = c.execute("SELECT u.model, COUNT(*), SUM(u.documents), SUM(u.charged_usd) FROM usage u "
                           "JOIN keys k ON k.key_hash = u.key_hash WHERE k.account_id = ? GROUP BY u.model", (account_id,)).fetchall()
        daily = {d: (n, ch) for d, n, ch in c.execute(
            f"SELECT {'CAST(FLOOR(u.ts / 86400) AS INTEGER)' if c.pg else 'CAST(u.ts / 86400 AS INTEGER)'} d, COUNT(*), SUM(u.charged_usd) FROM usage u "
            "JOIN keys k ON k.key_hash = u.key_hash WHERE k.account_id = ? AND u.ts >= ? GROUP BY d",
            (account_id, (today - days + 1) * 86400))}
        bal = c.execute("SELECT credit_usd FROM accounts WHERE id = ?", (account_id,)).fetchone()[0]
    return {"credit_remaining_usd": round(bal, 6),
            "by_model": {m: {"requests": n, "documents": d or 0, "charged_usd": round(ch or 0, 6)} for m, n, d, ch in models},
            "daily": [{"date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)), "requests": daily.get(d, (0, 0))[0],
                       "charged_usd": round(daily.get(d, (0, 0))[1], 6)} for d in range(today - days + 1, today + 1)]}


def requests(account_id: int, key_id: str | None = None, before: int | None = None, limit: int = 50) -> dict:
    """Charged calls, newest first. `next` is the `before` value of the following page (None on the last)."""
    q, a = "WHERE k.account_id = ?", [account_id]
    if key_id:
        q += " AND k.name = ?"; a.append(key_id)
    with B.DB.read() as c:
        if before is not None:
            q += f" AND u.{c.row_id} < ?"; a.append(before)
        rows = c.execute(f"SELECT u.{c.row_id}, u.ts, u.model, u.documents, u.verify, u.byok, u.charged_usd, u.request_id, "
                         "COALESCE(k.label, k.name) FROM usage u JOIN keys k ON k.key_hash = u.key_hash "
                         f"{q} ORDER BY u.{c.row_id} DESC LIMIT ?", (*a, limit + 1)).fetchall()
    out = [{"id": i, "ts": ts, "model": m, "documents": d, "verify": bool(v), "byok": bool(b), "charged_usd": round(ch, 6),
            "request_id": rid, "key": la} for i, ts, m, d, v, b, ch, rid, la in rows[:limit]]
    return {"requests": out, "next": out[-1]["id"] if len(rows) > limit else None}
