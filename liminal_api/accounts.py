"""Web-app accounts: email + password sign-in, sessions, and the API keys an account owns.

Same database as billing. An account has ONE balance shared by all its keys, so a new or replacement
key works at once and revoking a key strands no credit. Passwords are scrypt hashes; session tokens and API keys are
stored only as sha256. Emails are not verified (nothing sends mail yet), so never grant credit for signing up.

Admins: only LIMINAL_ADMIN_EMAIL (comma-separated) decides who is one, checked on every request; nothing in the database
does. At start, a listed email without an account gets one with LIMINAL_ADMIN_PASSWORD, which must be replaced at the
first sign-in. An account that already exists keeps its password. Nobody can sign up with a listed email.
HTTP endpoints: liminal_api/account_routes.py. Operator commands: liminal_api/admin.py.
"""
from __future__ import annotations

import hashlib, hmac, json, logging, math, os, re, secrets, time

from liminal_api import billing as B
from liminal_api import geo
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


def _country(country: str | None) -> str | None:
    try:
        return geo.code(country)
    except ValueError as e:
        raise AccountError(str(e)) from None


# --- accounts and sessions ------------------------------------------------------------------------------------------
def create_account(email: str, password: str, credit: float = 0.0, must_change: bool = False, by: str | None = None,
                   country: str | None = None) -> int:
    """`by`: the admin who made it, for the change log (None = the person signed up)."""
    email, country, pw = _email(email), _country(country), _hash_password(password)
    with B.DB.write() as c:
        row = c.execute("INSERT INTO accounts (email, password, credit_usd, created, must_change, country) VALUES (?,?,?,?,?,?) "
                        "ON CONFLICT (email) DO NOTHING RETURNING id",
                        (email, pw, float(credit), time.time(), int(must_change), country)).fetchone()
        if row is None:
            raise AccountError("an account with this email already exists" + ("" if by else "; sign in instead"), 409)
        if by:
            B.log_change(c, by, "create account", email, None, f"{B._money(float(credit))} credit")
        return row[0]


def authenticate(email: str, password: str) -> int | None:
    with B.DB.read() as c:
        row = c.execute("SELECT id, password FROM accounts WHERE email = ?", (email.strip().lower(),)).fetchone()
    ok = _check_password(password[:MAX_PASSWORD + 1], row[1] if row else _NOBODY)
    return row[0] if row and ok else None


def set_password(email: str, password: str, by: str = B.CLI) -> None:
    pw = _hash_password(password)
    with B.DB.write() as c:
        acct = _id(c, email)
        c.execute("UPDATE accounts SET password = ?, must_change = 0 WHERE id = ?", (pw, acct))
        c.execute("DELETE FROM sessions WHERE account_id = ?", (acct,))
        B.log_change(c, by, "reset password", email.strip().lower())


def replace_password(account_id: int, password: str) -> None:
    """The first sign-in with a password someone else chose: its owner picks their own. Ends every session."""
    pw = _hash_password(password)
    with B.DB.write() as c:
        stored, must_change = c.execute("SELECT password, must_change FROM accounts WHERE id = ?" + c.for_update, (account_id,)).fetchone()
        if not must_change:
            raise AccountError("this password was already changed", 403)
        if _check_password(password, stored):
            raise AccountError("choose a password that is different from the temporary one")
        c.execute("UPDATE accounts SET password = ?, must_change = 0 WHERE id = ?", (pw, account_id))
        c.execute("DELETE FROM sessions WHERE account_id = ?", (account_id,))


def top_up(email: str, amount: float, by: str = B.CLI) -> float:
    with B.DB.write() as c:
        acct = _id(c, email)
        old = c.execute("SELECT credit_usd FROM accounts WHERE id = ?" + c.for_update, (acct,)).fetchone()[0]
        new = old + float(amount)
        if new < 0:
            raise AccountError(f"the balance is {B._money(old)}; it cannot go below zero")
        c.execute("UPDATE accounts SET credit_usd = ? WHERE id = ?", (new, acct))
        if amount > 0:
            B.close_credit_request(c, acct)
        B.log_change(c, by, "top up account", email.strip().lower(), B._money(old), B._money(new))
        return new


# --- requests for credit: there is no online payment yet, so an account asks and an admin tops it up -------------------
def credit_request(account_id: int) -> dict | None:
    with B.DB.read() as c:
        row = c.execute("SELECT amount_usd, note, ts FROM credit_requests WHERE account_id = ?", (account_id,)).fetchone()
    return dict(zip(("amount_usd", "note", "ts"), row)) if row else None


def ask_for_credit(account_id: int, amount: float, note: str) -> dict:
    """An account has one open request; asking again replaces it."""
    with B.DB.write() as c:
        c.execute("INSERT INTO credit_requests (account_id, amount_usd, note, ts) VALUES (?,?,?,?) ON CONFLICT (account_id) "
                  "DO UPDATE SET amount_usd = excluded.amount_usd, note = excluded.note, ts = excluded.ts",
                  (account_id, float(amount), note.strip(), time.time()))
    return credit_request(account_id)


def credit_requests(limit: int = 50) -> dict:
    """Open requests, the longest-waiting first."""
    with B.DB.read() as c:
        rows = c.execute("SELECT a.email, r.amount_usd, r.note, r.ts, a.credit_usd FROM credit_requests r JOIN accounts a "
                         "ON a.id = r.account_id ORDER BY r.ts, a.id LIMIT ?", (limit,)).fetchall()
        total = c.execute("SELECT COUNT(*) FROM credit_requests").fetchone()[0]
    return {"requests": [dict(zip(("email", "amount_usd", "note", "ts", "credit_usd"), r)) for r in rows], "total": total}


def dismiss_credit_request(email: str, by: str) -> None:
    with B.DB.write() as c:
        if not B.close_credit_request(c, _id(c, email)):
            raise AccountError("this account has no open request", 404)
        B.log_change(c, by, "dismiss credit request", email.strip().lower())


def set_country(email: str, country: str | None, by: str = B.CLI) -> str | None:
    country = _country(country)
    with B.DB.write() as c:
        acct = _id(c, email)
        old = c.execute("SELECT country FROM accounts WHERE id = ?" + c.for_update, (acct,)).fetchone()[0]
        if old != country:
            c.execute("UPDATE accounts SET country = ? WHERE id = ?", (country, acct))
            B.log_change(c, by, "set country", email.strip().lower(), old, country)
    return country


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


def find_accounts(search: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
    with B.DB.read() as c:
        rows = c.execute("SELECT email, credit_usd, created, must_change, (SELECT COUNT(*) FROM keys WHERE account_id = accounts.id "
                         "AND active = 1), country FROM accounts WHERE email LIKE ? ESCAPE '!' ORDER BY created DESC, id DESC LIMIT ? OFFSET ?",
                         (B.like(search), limit, offset)).fetchall()
    return [{"email": e, "credit_usd": round(cr, 6), "created": ts, "temporary_password": bool(m), "active_keys": n,
             "admin": is_admin(e), "country": cc} for e, cr, ts, m, n, cc in rows]


# --- admins ---------------------------------------------------------------------------------------------------------
def admin_emails() -> list[str]:
    return [e.strip().lower() for e in os.environ.get("LIMINAL_ADMIN_EMAIL", "").split(",") if e.strip()]


def is_admin(email: str) -> bool:
    return email.lower() in admin_emails()


def set_up_admins() -> None:
    """At server start: every listed email has an account afterwards, or the server does not start."""
    log, emails = logging.getLogger("liminal_api"), admin_emails()
    if emails and not B.billing_on():
        log.warning(json.dumps({"event": "admin_ignored", "why": "LIMINAL_ADMIN_EMAIL needs LIMINAL_BILLING=1"}))
        return
    if not B.billing_on():
        return
    password = os.environ.get("LIMINAL_ADMIN_PASSWORD", "")
    with B.DB.read() as c:
        known = {e: bool(seen) for e, seen in c.execute("SELECT email, admin_seen FROM accounts").fetchall()} if emails else {}
    missing = [e for e in emails if e not in known]
    if missing and not password:
        raise RuntimeError(f"LIMINAL_ADMIN_EMAIL lists {', '.join(missing)}, which has no account: set LIMINAL_ADMIN_PASSWORD "
                           "(a temporary password for the first sign-in) or create the account first")
    for e in missing:
        try:
            create_account(e, password, must_change=True, by="server start")
            log.warning(json.dumps({"event": "admin_created", "email": e}))
        except AccountError as err:
            if err.status != 409:                       # 409: another process of this server just created it
                raise RuntimeError(f"cannot create the admin account {e}: {err}") from None
    for e in emails:
        if known.get(e) is False:
            log.warning(json.dumps({"event": "admin_promoted", "email": e, "note": "this account existed before and keeps its "
                                    "password; make sure you know who created it"}))
    with B.DB.write() as c:
        marks = ",".join("?" * len(emails)) or "''"
        c.execute(f"UPDATE accounts SET admin_seen = 0 WHERE admin_seen = 1 AND email NOT IN ({marks})", emails)
        if emails:
            c.execute(f"UPDATE accounts SET admin_seen = 1 WHERE email IN ({marks})", emails)


def start_session(account_id: int) -> str:
    token, now = secrets.token_urlsafe(32), time.time()
    with B.DB.write() as c:
        c.execute("DELETE FROM sessions WHERE expires < ?", (now,))
        c.execute("INSERT INTO sessions (token_hash, account_id, created, expires) VALUES (?,?,?,?)", (B.hash_key(token), account_id, now, now + SESSION_SECONDS))
    return token


def session_account(token: str) -> dict | None:
    with B.DB.read() as c:
        row = c.execute("SELECT a.id, a.email, a.must_change FROM sessions s JOIN accounts a ON a.id = s.account_id "
                        "WHERE s.token_hash = ? AND s.expires > ?", (B.hash_key(token), time.time())).fetchone()
    return {"id": row[0], "email": row[1], "must_change": bool(row[2])} if row else None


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
