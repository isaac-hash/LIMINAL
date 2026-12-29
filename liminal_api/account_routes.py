"""HTTP endpoints behind the web app's sign-in, dashboard, history and keys pages.

A browser signs in with a session cookie (HttpOnly, SameSite=Strict, Secure except on localhost). Every request that
changes something must carry `X-Liminal-App: 1`: another site cannot send that header without a CORS grant, and this
API gives none. Usage is GET /v1/usage (in app.py), which answers for the signed-in account when no API key is sent.
"""
from __future__ import annotations

import os, threading, time
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr

from liminal_api import accounts as A
from liminal_api import billing as B
from liminal_api.memory import Memory

COOKIE = "liminal_session"
_LOCAL = {"localhost", "127.0.0.1", "::1"}


def signup_open() -> bool:
    return os.environ.get("LIMINAL_SIGNUP", "").lower() in ("1", "true", "yes", "on")


def signed_in(request: Request) -> dict | None:
    token = request.cookies.get(COOKIE)
    return A.session_account(token) if token else None


class Throttle:
    """At most `limit` attempts per `window` seconds for each id (in memory, per process, like the API's limits)."""

    def __init__(self, limit: int, window: float):
        self.limit, self.window, self.lock, self.seen = limit, window, threading.Lock(), {}

    def allow(self, who) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.seen) > 10_000:
                self.seen = {k: v for k, v in self.seen.items() if v[-1] > now - self.window}
            recent = [t for t in self.seen.get(who, []) if t > now - self.window]
            ok = len(recent) < self.limit
            self.seen[who] = recent + [now] if ok else (recent or [now])
        return ok


by_ip, by_login = Throttle(30, 300), Throttle(8, 300)


def throttle(request: Request, who: str) -> None:
    ip = request.client.host if request.client else "?"
    if not by_ip.allow(ip) or not by_login.allow((ip, who.strip().lower())):
        raise A.AccountError("too many attempts; wait a few minutes and try again", 429)


# --- request and response bodies ------------------------------------------------------------------------------------
class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: SecretStr = Field(max_length=A.MAX_PASSWORD)


class SignUp(Credentials):
    country: str | None = Field(None, max_length=2)


class KeyLabel(BaseModel):
    label: str = Field(max_length=200)


class ExistingKey(BaseModel):
    key: SecretStr = Field(max_length=200)


class NewPassword(BaseModel):
    password: SecretStr = Field(max_length=A.MAX_PASSWORD)


class SessionOut(BaseModel):
    accounts: bool
    signup: bool
    email: str | None
    admin: bool
    must_change_password: bool


class SignedIn(BaseModel):
    email: str


class Done(BaseModel):
    ok: bool = True


class KeyOut(BaseModel):
    id: str
    label: str
    hint: str | None
    active: bool
    created: float
    last_used: float | None
    requests: int
    charged_usd: float


class KeyList(BaseModel):
    keys: list[KeyOut]


class NewKey(BaseModel):
    id: str
    label: str
    key: str


class ClaimedKey(BaseModel):
    id: str
    credit_moved_usd: float


class RequestOut(BaseModel):
    id: int
    ts: float
    model: str
    documents: int
    verify: bool
    byok: bool
    charged_usd: float
    request_id: str | None
    key: str


class RequestPage(BaseModel):
    requests: list[RequestOut]
    next: int | None


class CreditAsk(BaseModel):
    amount: float = Field(ge=1, le=10_000, allow_inf_nan=False)
    note: str = Field("", max_length=500)


class CreditRequest(BaseModel):
    amount_usd: float
    note: str
    ts: float


class OpenRequest(BaseModel):
    request: CreditRequest | None


class FactOut(BaseModel):
    namespace: str
    key: str
    records: int
    last_recorded: float


class FactPage(BaseModel):
    facts: list[FactOut]
    next: int | None


class FactDetail(BaseModel):
    current: dict      # the same shape as one fact of POST /v1/memory/current
    records: list[dict]


# --- dependencies ---------------------------------------------------------------------------------------------------
def no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


def accounts_on() -> None:
    if not B.billing_on():
        raise A.AccountError("accounts are off on this server (set LIMINAL_BILLING=1)", 404)


def from_the_app(x_liminal_app: Annotated[str | None, Header()] = None) -> None:
    if x_liminal_app != "1":
        raise A.AccountError("missing X-Liminal-App header", 403)


def current_account(request: Request) -> int:
    acct = signed_in(request)
    if acct is None:
        raise A.AccountError("sign in first", 401)
    if acct["must_change"]:
        raise A.AccountError("choose your own password first", 403)
    return acct["id"]


def memory_store(request: Request) -> Memory:
    return request.app.state.memory()


AccountId = Annotated[int, Depends(current_account)]
MemoryDep = Annotated[Memory, Depends(memory_store)]
CHANGES = [Depends(from_the_app)]      # on every route that changes something

auth = APIRouter(prefix="/v1/auth", tags=["web app: sign-in"], dependencies=[Depends(no_store)])
router = APIRouter(prefix="/v1/account", tags=["web app: account"], dependencies=[Depends(no_store), Depends(accounts_on)])


# --- sign-in --------------------------------------------------------------------------------------------------------
def _welcome(request: Request, response: Response, account_id: int) -> SignedIn:
    old = request.cookies.get(COOKIE)
    if old:
        A.end_session(old)
    token = A.start_session(account_id)
    response.set_cookie(COOKIE, token, max_age=A.SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=request.url.hostname not in _LOCAL, path="/")
    return SignedIn(email=A.session_account(token)["email"])


@auth.get("/session")
def session(request: Request) -> SessionOut:
    """Who is signed in, and what this server allows. Always 200, so the app can ask before showing a page."""
    on = B.billing_on()
    acct = signed_in(request) if on else None
    return SessionOut(accounts=on, signup=on and signup_open(), email=acct["email"] if acct else None,
                      admin=bool(acct) and A.is_admin(acct["email"]), must_change_password=bool(acct) and acct["must_change"])


@auth.post("/signup", status_code=201, dependencies=[Depends(accounts_on), *CHANGES])
def signup(request: Request, response: Response, body: SignUp) -> SignedIn:
    if not signup_open():
        raise A.AccountError("sign-up is closed on this server; ask the operator for an account", 403)
    if A.is_admin(body.email.strip()):       # emails are not verified, so this must not be a way to become an admin
        raise A.AccountError("this email cannot be used to sign up; ask the operator", 403)
    throttle(request, body.email)
    return _welcome(request, response, A.create_account(body.email, body.password.get_secret_value(), country=body.country))


@auth.post("/login", dependencies=[Depends(accounts_on), *CHANGES])
def login(request: Request, response: Response, body: Credentials) -> SignedIn:
    throttle(request, body.email)
    acct = A.authenticate(body.email, body.password.get_secret_value())
    if acct is None:
        raise A.AccountError("wrong email or password", 401)
    return _welcome(request, response, acct)


@auth.post("/password", dependencies=[Depends(accounts_on), *CHANGES])
def choose_password(request: Request, response: Response, body: NewPassword) -> SignedIn:
    """Replace a temporary password. Only for an account that has one."""
    acct = signed_in(request)
    if acct is None:
        raise A.AccountError("sign in first", 401)
    A.replace_password(acct["id"], body.password.get_secret_value())
    return _welcome(request, response, acct["id"])


@auth.post("/logout", dependencies=[Depends(accounts_on), *CHANGES])
def logout(request: Request, response: Response) -> Done:
    if request.cookies.get(COOKIE):
        A.end_session(request.cookies[COOKIE])
    response.delete_cookie(COOKIE, path="/")
    return Done()


# --- keys -----------------------------------------------------------------------------------------------------------
@router.get("/keys")
def list_keys(account_id: AccountId) -> KeyList:
    return KeyList(keys=A.list_keys(account_id))


@router.post("/keys", status_code=201, dependencies=CHANGES)
def create_key(account_id: AccountId, body: KeyLabel) -> NewKey:
    return NewKey(**A.create_key(account_id, body.label))


@router.post("/keys/claim", dependencies=CHANGES)
def claim_key(request: Request, account_id: AccountId, body: ExistingKey) -> ClaimedKey:
    throttle(request, f"claim:{account_id}")
    return ClaimedKey(**A.claim_key(account_id, body.key.get_secret_value()))


# `:path` because a key made with the admin CLI may have any name, and that name is its id
@router.patch("/keys/{key_id:path}", dependencies=CHANGES)
def rename_key(account_id: AccountId, key_id: str, body: KeyLabel) -> Done:
    A.rename_key(account_id, key_id, body.label)
    return Done()


@router.delete("/keys/{key_id:path}", dependencies=CHANGES)
def revoke_key(account_id: AccountId, key_id: str) -> Done:
    A.revoke_key(account_id, key_id)
    return Done()


# --- asking for credit ------------------------------------------------------------------------------------------------
@router.get("/credit-request")
def open_credit_request(account_id: AccountId) -> OpenRequest:
    return OpenRequest(request=A.credit_request(account_id))


@router.post("/credit-request", dependencies=CHANGES)
def ask_for_credit(request: Request, account_id: AccountId, body: CreditAsk) -> OpenRequest:
    """Ask the operator for credit. Nothing is charged; asking again replaces the open request."""
    throttle(request, f"credit:{account_id}")
    return OpenRequest(request=A.ask_for_credit(account_id, body.amount, body.note))


# --- history --------------------------------------------------------------------------------------------------------
Limit = Annotated[int, Query(ge=1, le=200)]


@router.get("/requests")
def list_requests(account_id: AccountId, key_id: str = "", before: int | None = None, limit: Limit = 50) -> RequestPage:
    return RequestPage(**A.requests(account_id, key_id or None, before, limit))


@router.get("/memory")
def list_facts(account_id: AccountId, memory: MemoryDep, key_id: str, offset: Annotated[int, Query(ge=0)] = 0,
               limit: Limit = 50) -> FactPage:
    """The facts recorded with one of the account's keys (memory is separate per key)."""
    rows = memory.browse(A.memory_owner(account_id, key_id), limit + 1, offset)
    return FactPage(facts=rows[:limit], next=offset + limit if len(rows) > limit else None)


@router.get("/memory/fact")
def get_fact(account_id: AccountId, memory: MemoryDep, key_id: str, namespace: str, key: str) -> FactDetail:
    """One fact: what LIMINAL says it is now, and every record behind it."""
    owner = A.memory_owner(account_id, key_id)
    return FactDetail(current=memory.current(owner, namespace, key), records=memory.history(owner, namespace, key))


# --- errors, in the API's {"error": {...}} shape ----------------------------------------------------------------------
_KIND = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error"}


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": _KIND.get(status, "invalid_request_error"), "code": status}},
                        status_code=status, headers={"Cache-Control": "no-store"})


def install(app: FastAPI) -> None:
    # For the web app, not for customers: left out of the public listing at /docs.
    app.include_router(auth, include_in_schema=False)
    app.include_router(router, include_in_schema=False)
    from liminal_api import admin_routes
    app.include_router(admin_routes.router, include_in_schema=False)

    @app.exception_handler(A.AccountError)
    def refused(request: Request, e: A.AccountError) -> JSONResponse:
        return _error(e.status, str(e))

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, e: RequestValidationError) -> JSONResponse:
        # FastAPI's default reply repeats the input, which can be a password or a key: name only the field.
        return _error(422, "; ".join(f"{'.'.join(map(str, x['loc'][1:])) or 'body'}: {x['msg']}" for x in e.errors()[:5]))
