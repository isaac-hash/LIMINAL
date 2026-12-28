"""HTTP endpoints behind the web app's admin page: overview, quality, memory settings, keys, accounts and the change log.

They call the same functions as the admin CLI, with the admin's email for the change log. Who is an admin comes from
LIMINAL_ADMIN_EMAIL on every request (liminal_api/accounts.py); for anyone else who is signed in, these paths do not exist.
"""
from __future__ import annotations

import secrets
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from liminal_api import accounts as A
from liminal_api import billing as B
from liminal_api import geo
from liminal_api import quality as Q
from liminal_api.account_routes import CHANGES, Limit, MemoryDep, accounts_on, current_account, no_store, signed_in


def current_admin(request: Request) -> str:
    acct = signed_in(request)
    if acct is not None and not A.is_admin(acct["email"]):
        raise A.AccountError(f"no such endpoint: {request.url.path}", 404)
    current_account(request)                 # signed in, and not on a temporary password
    return acct["email"]


Admin = Annotated[str, Depends(current_admin)]
router = APIRouter(prefix="/v1/admin", tags=["web app: admin"],
                   dependencies=[Depends(no_store), Depends(accounts_on), Depends(current_admin)])
Offset = Annotated[int, Query(ge=0)]
Search = Annotated[str, Query(max_length=200)]
Name = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[^\x00-\x1f]*\S[^\x00-\x1f]*$")]
Credit = Annotated[float, Field(ge=0, le=100_000, allow_inf_nan=False)]
Amount = Annotated[float, Field(gt=0, le=100_000, allow_inf_nan=False)]


Country = Annotated[str | None, Field(max_length=2)]


class SettingIn(BaseModel):
    value: str = Field(max_length=40)
    key: str | None = None        # a key's name; None = the whole server


class NewKeyIn(BaseModel):
    name: Name
    credit: Credit = 0
    country: Country = None


class KeyTopUp(BaseModel):
    name: str
    amount: Amount


class KeyCountry(BaseModel):
    name: str
    country: Country


class KeyActive(BaseModel):
    name: str
    active: bool


class NewAccountIn(BaseModel):
    email: str = Field(max_length=254)
    credit: Credit = 0
    country: Country = None


class AccountTopUp(BaseModel):
    email: str = Field(max_length=254)
    amount: Amount


class AccountEmail(BaseModel):
    email: str = Field(max_length=254)


class AccountCountry(BaseModel):
    email: str = Field(max_length=254)
    country: Country


class QualityRun(BaseModel):
    suite: str = Field(max_length=40)


def _do(f, *args, **kw):
    try:
        return f(*args, **kw)
    except KeyError:
        raise A.AccountError("no such key", 404) from None
    except ValueError as e:
        raise A.AccountError(str(e)) from None


# --- overview ---------------------------------------------------------------------------------------------------------
@router.get("/overview")
def overview(country: Annotated[str | None, Query(max_length=7)] = None, by: Literal["customer", "request"] = "customer") -> dict:
    """The whole server's last 30 days, and the customers behind them; those low on credit come first. `country` (a code, or
    `unknown`) keeps the calls of customers in that country, or with by=request the calls that came from it."""
    return B.overview(country=None if not country else "" if country == "unknown" else _do(geo.code, country), by=by)


# --- quality ----------------------------------------------------------------------------------------------------------
@router.get("/quality")
def quality(request: Request) -> dict:
    """Saved results of the fixed questions, and how customers' answers were labelled each day."""
    return {"suites": Q.results(request.app.state.engines), "live": B.trust_by_day()}


@router.post("/quality/run", dependencies=CHANGES)
def run_quality(request: Request, admin: Admin, body: QualityRun) -> dict:
    """Ask every question of one suite now (seconds; `documents` calls the upstream LLM and costs money)."""
    make = request.app.state.engines.get(body.suite)
    if make is None:
        raise A.AccountError("no such check", 404)
    try:
        return Q.run(body.suite, make(), admin)
    except Q.Busy as e:
        raise A.AccountError(str(e), 409) from None
    except (RuntimeError, httpx.HTTPError) as e:         # no upstream key, or the upstream LLM failed: nothing was saved
        why = str(e) if isinstance(e, RuntimeError) else f"the upstream reader model failed ({type(e).__name__})"
        raise A.AccountError(why, 502) from None


# --- memory settings --------------------------------------------------------------------------------------------------
@router.get("/settings")
def settings(key: str | None = None) -> dict:
    """Each setting's value and where it comes from: the key, the server, the environment or the default."""
    return {"settings": _do(B.show_settings, key)}


@router.put("/settings/{name}", dependencies=CHANGES)
def set_setting(admin: Admin, name: str, body: SettingIn) -> dict:
    _do(B.set_setting, name, body.value, body.key, by=admin)
    return settings(body.key)


@router.delete("/settings/{name}", dependencies=CHANGES)
def reset_setting(admin: Admin, name: str, key: str | None = None) -> dict:
    _do(B.reset_setting, name, key, by=admin)
    return settings(key)


# --- keys -------------------------------------------------------------------------------------------------------------
@router.get("/keys")
def keys(memory: MemoryDep, search: Search = "", offset: Offset = 0, limit: Limit = 50) -> dict:
    rows = B.find_keys(search, limit + 1, offset)
    more, rows = len(rows) > limit, rows[:limit]
    owners = [r.pop("mem_owner") for r in rows]
    held = memory.counts([o for o in owners if o])
    for r, o in zip(rows, owners):
        r["records"] = held.get(o, 0) if o else None        # None: an old key that was not used since the upgrade
    return {"keys": rows, "next": offset + limit if more else None}


@router.post("/keys", status_code=201, dependencies=CHANGES)
def create_key(admin: Admin, body: NewKeyIn) -> dict:
    """The key is in this reply only; the server keeps a hash."""
    name = body.name.strip()
    return {"name": name, "key": _do(B.create_key, name, body.credit, by=admin, country=body.country)}


# The key's name goes in the body: it may hold any characters.
@router.post("/keys/top-up", dependencies=CHANGES)
def top_up_key(admin: Admin, body: KeyTopUp) -> dict:
    return {"credit_usd": round(_do(B.top_up, body.name, body.amount, by=admin), 6)}


@router.post("/keys/country", dependencies=CHANGES)
def key_country(admin: Admin, body: KeyCountry) -> dict:
    return {"country": _do(B.set_country, body.name, body.country, by=admin)}


@router.post("/keys/active", dependencies=CHANGES)
def set_active(admin: Admin, body: KeyActive) -> dict:
    _do(B.set_active, body.name, body.active, by=admin)
    return {"active": body.active}


# --- accounts ---------------------------------------------------------------------------------------------------------
@router.get("/accounts")
def accounts(search: Search = "", offset: Offset = 0, limit: Limit = 50) -> dict:
    rows = A.find_accounts(search, limit + 1, offset)
    return {"accounts": rows[:limit], "next": offset + limit if len(rows) > limit else None}


@router.post("/accounts", status_code=201, dependencies=CHANGES)
def create_account(admin: Admin, body: NewAccountIn) -> dict:
    """The temporary password is in this reply only; its owner must replace it at the first sign-in."""
    password = secrets.token_urlsafe(12)
    A.create_account(body.email, password, body.credit, must_change=True, by=admin, country=body.country)
    return {"email": body.email.strip().lower(), "password": password}


@router.post("/accounts/top-up", dependencies=CHANGES)
def top_up_account(admin: Admin, body: AccountTopUp) -> dict:
    return {"credit_usd": round(A.top_up(body.email, body.amount, by=admin), 6)}


@router.post("/accounts/country", dependencies=CHANGES)
def account_country(admin: Admin, body: AccountCountry) -> dict:
    return {"country": A.set_country(body.email, body.country, by=admin)}


# --- requests for credit ----------------------------------------------------------------------------------------------
@router.get("/credit-requests")
def credit_requests(limit: Limit = 50) -> dict:
    """Accounts that asked for credit and are still waiting. Topping one up closes its request."""
    return A.credit_requests(limit)


@router.post("/credit-requests/dismiss", dependencies=CHANGES)
def dismiss_credit_request(admin: Admin, body: AccountEmail) -> dict:
    A.dismiss_credit_request(body.email, by=admin)
    return {"ok": True}


# --- change log -------------------------------------------------------------------------------------------------------
@router.get("/changes")
def changes(before: int | None = None, limit: Limit = 50) -> dict:
    return B.changes(before, limit)
