"""LIMINAL API: an OpenAI-compatible model provider, so any gateway (Cencori, OpenRouter) or OpenAI client can call it.

    uvicorn liminal_api.app:app --port 8088

Models (POST /v1/chat/completions, "model" field):
  liminal/decide     last user message = JSON {"quantities": [...], "claims": [...], "checks": [...]}
                     -> the value to believe per quantity, a trust/check label and an audit trail.
  liminal/documents  last user message = JSON {"question": ..., "documents": [...], "verify": bool}
                     (or plain text: "Question: ...", then "Document 1: ...", "Document 2: ...")
                     -> the answer(s), a trust/check label and which documents back each candidate.
The reply text is in choices[0].message.content (JSON for decide, or when response_format is json_object);
the full structured result is also in the top-level "liminal" field.

Environment:
  LIMINAL_API_KEYS        comma-separated keys clients must send as "Authorization: Bearer <key>" (unset = open, dev only)
  LIMINAL_UPSTREAM_KEY    key for the upstream reader LLM (documents model only); OPENROUTER_API_KEY also works
  LIMINAL_UPSTREAM_BASE   default https://openrouter.ai/api/v1
  LIMINAL_UPSTREAM_MODEL  default deepseek/deepseek-v4.1-flash
  LIMINAL_RPM_DECIDE      requests per minute per key for liminal/decide and decide-2 together (default 180; 0 = no limit)
  LIMINAL_RPM_DOCUMENTS   requests per minute per key for liminal/documents (default 60; 0 = no limit)
  LIMINAL_RPM_MEMORY      requests per minute per key for /v1/memory/* (default 180; 0 = no limit)
Rate limits are kept in memory per process: behind several workers or a gateway, set the gateway's limits too.
  DATABASE_URL            Postgres for everything LIMINAL stores; unset = SQLite files (see liminal_api/db.py)
  LIMINAL_BILLING=1       prepaid keys from the billing database (see liminal_api/billing.py and liminal_api.admin);
                          keys in LIMINAL_API_KEYS stay valid and unmetered. A call the balance cannot cover gets 402
                          before any upstream call is made.
  LIMINAL_THREADS / LIMINAL_ENGINE_COPIES / LIMINAL_MAX_BODY_BYTES / LIMINAL_UPSTREAM_TIMEOUT / LIMINAL_LOG_LEVEL /
  LIMINAL_SKIP_INTEGRITY: see liminal_api/README.md, "Running in production".
  LIMINAL_SIGNUP=1        anyone can create a web-app account (off by default: use `liminal_api.admin create-account`).
                          Accounts need LIMINAL_BILLING=1. See liminal_api/accounts.py.
  LIMINAL_ADMIN_EMAIL     who may use the admin page (comma-separated); LIMINAL_ADMIN_PASSWORD is a temporary password that
                          creates their account at the first start. See liminal_api/accounts.py.
Bring your own upstream key (liminal/documents): send X-Upstream-Key (optionally X-Upstream-Base, X-Upstream-Model);
the documents are then read on your key and only the LIMINAL fee is charged.
"""
from __future__ import annotations

import contextlib, hashlib, json, logging, math, os, queue, re, threading, time, traceback, uuid
from collections import Counter
from pathlib import Path

import httpx
import torch
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError

from liminal_api import account_routes as AR
from liminal_api import billing as B
from liminal_api import db as DBL
from liminal_api import decide as D
from liminal_api import demo
from liminal_api import documents as DOC
from liminal_api import geo
from liminal_api import memory as MEM

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "api"
torch.set_num_threads(int(os.environ.get("LIMINAL_THREADS", "2")))


@contextlib.asynccontextmanager
async def _lifespan(app):
    """Start: reach the database and check its tables, so a wrong DATABASE_URL stops the server instead of a request."""
    log.info(json.dumps({"event": "database", "kind": DBL.kind()}))
    if DBL.url():
        await run_in_threadpool(_open_database)
    await run_in_threadpool(AR.A.set_up_admins)
    geo.start()
    yield
    await run_in_threadpool(DBL.close)


def _open_database():
    try:
        with B.DB.read(), _mem().store.read():
            pass
    except DBL.Unavailable:
        raise RuntimeError("cannot reach the database in DATABASE_URL") from None


app = FastAPI(title="LIMINAL API", version="0.2.0", lifespan=_lifespan)
log = logging.getLogger("liminal_api")
if not log.handlers:
    _h = logging.StreamHandler(); _h.setFormatter(logging.Formatter("%(message)s")); log.addHandler(_h)
    log.setLevel(os.environ.get("LIMINAL_LOG_LEVEL", "INFO"))
MAX_BODY = int(os.environ.get("LIMINAL_MAX_BODY_BYTES", str(4 * 1024 * 1024)))


def _verify_models() -> dict:
    """Every model file must match the sha256 in models/api/manifest.json: a swapped or corrupted file stops the
    server at start (set LIMINAL_SKIP_INTEGRITY=1 only for local experiments)."""
    man = json.loads((MODELS / "manifest.json").read_text())
    status = {}
    for name, m in man.items():
        f = MODELS / m["file"]
        if not f.exists():
            status[name] = "missing"; continue
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        status[name] = "ok" if got == m.get("sha256") else f"sha256 mismatch ({got[:16]} != {str(m.get('sha256'))[:16]})"
    bad = {k: v for k, v in status.items() if v not in ("ok", "missing")}
    if bad and os.environ.get("LIMINAL_SKIP_INTEGRITY") != "1":
        raise RuntimeError(f"model files do not match models/api/manifest.json: {bad}")
    return status


MODEL_STATUS = _verify_models()
COPIES = max(1, int(os.environ.get("LIMINAL_ENGINE_COPIES", "1")))   # more copies were slower on 4 cores (GIL); scale with processes


def _make_decide():
    e = D.Engine(MODELS / "decide_liminal.pt")
    e.tested_links = 8       # exact far-end accuracy to 8 links with adaptive steps (SUMMARY AF)
    e.temperature = 1.0      # pinned: keeps the as-trained trust policy (min_independent 1) unless a request says otherwise
    return e


def _make_decide2():
    # liminal/decide-2: trained on deep cross-checked chains with a per-step reach probe (SUMMARY AH). Exact to 32
    # links in tests, same results as liminal/decide on ordinary requests. Larger graph limits, ~3 steps per link.
    e = D.Engine(MODELS / "decide2_liminal.pt", slots=160, quantities=48, max_factors=400, steps=(12, 3, 160),
                 fit_batch=True)
    e.tested_links = 32
    e.temperature = 1.0      # pinned, as decide-1
    return e


def _make_decide_many():
    # liminal/decide-many: trained on worlds with 1-50 reports per figure and widely varying, noisy reliabilities
    # (SUMMARY BI). Matches exact Bayes on those worlds (0.980 vs weighted vote 0.931); same as liminal/decide on
    # ordinary requests (0.964 vs 0.965). For many sources or many agents answering the same question.
    e = D.Engine(MODELS / "decide_many_liminal.pt", fit_batch=True, features="v2")
    e.tested_links = 8
    return e


def _make_decide_combined():
    # the default liminal/decide since SUMMARY BO: many-report features + decide-2's long-chain training (reach probe).
    # Quality suite 25 / 13 trusted / 0 wrong; exact on cross-checked chains to 40 links; 0.977 on many-report worlds.
    e = D.Engine(MODELS / "decide_combined_liminal.pt", slots=160, quantities=48, max_factors=400, steps=(12, 3, 160),
                 fit_batch=True, features="v2")
    e.tested_links = 32
    return e


class _Pool:
    """A few copies of one engine (each ~200 KB): a request borrows one, so requests never share an engine's
    per-request state (step count, reliabilities) and up to COPIES run at once."""

    def __init__(self, make, n):
        self.q: queue.Queue = queue.Queue()
        for _ in range(n):
            self.q.put(make())

    def run(self, req):
        eng = self.q.get()
        try:
            return eng.decide(req)
        finally:
            self.q.put(eng)


_decide_pool = _Pool(_make_decide, COPIES)
_decide2_pool = _Pool(_make_decide2, COPIES) if (MODELS / "decide2_liminal.pt").exists() else None
# On by default since SUMMARY BM (quality suite 25/26 right, 13 trusted, 0 trusted wrong); LIMINAL_ENABLE_DECIDE_MANY=0
# turns it off. It was off after BJ, when it trusted a figure whose sources disagreed inside the 2% tolerance.
_decide_many_pool = (_Pool(_make_decide_many, COPIES) if (MODELS / "decide_many_liminal.pt").exists()
                     and os.environ.get("LIMINAL_ENABLE_DECIDE_MANY", "1") != "0" else None)
_decide, _decide2 = _decide_pool, _decide2_pool   # older names, kept for scripts and tests
# liminal/decide = the many-report model since 2026-12-29 (SUMMARY BN); liminal/decide-1 stays pinned to the first model
_decide_combined_pool = (_Pool(_make_decide_combined, COPIES) if (MODELS / "decide_combined_liminal.pt").exists()
                         and _decide_many_pool else None)
_default_decide_pool = _decide_combined_pool or _decide_many_pool or _decide_pool
DECIDE = {"liminal/decide": lambda: _default_decide_pool, "liminal/decide-1": lambda: _decide_pool,
          "liminal/decide-2": lambda: _decide2_pool,
          **({"liminal/decide-many": lambda: _decide_many_pool} if _decide_many_pool else {})}
_documents = None  # loaded on first use (needs no upstream key until called)
_DOC_INIT = threading.Lock()
# The model runs off the event loop, so health checks and other requests keep answering while it works.


def _run_decide(pool, req):
    return pool.run(req)


def _documents_engine():
    global _documents
    with _DOC_INIT:
        if _documents is None:
            _documents = DOC.Engine(MODELS / "documents_liminal.pt")
    return _documents

MODEL_CARDS = [
    {"id": "liminal/decide", "object": "model", "owned_by": "liminal", "created": 1798000000,
     "description": "Pick the value to believe for each quantity from conflicting, sourced claims; trust label + audit trail. "
                    "Since 2026-12-29 one model for many reports and long chains of checks (tested to 40 links); "
                    "pin liminal/decide-1 for the first model.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0001"}, "context_length": 65536,
     "supported_features": ["json_mode"]},
    {"id": "liminal/decide-2", "object": "model", "owned_by": "liminal", "created": 1798156800,
     "description": "As liminal/decide, also for long chains of cross-checks (tested exact to 32 linked figures; up to 48 "
                    "per linked group). Kept for callers who pinned it; liminal/decide now also handles long chains.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0001"}, "context_length": 65536,
     "supported_features": ["json_mode"]},
    {"id": "liminal/documents", "object": "model", "owned_by": "liminal", "created": 1798000000,
     "description": "Answer a question from documents that may disagree: an LLM reads each document, LIMINAL decides.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0005"}, "context_length": 131072,
     "supported_features": ["json_mode"]},
]
if _decide_many_pool:
    MODEL_CARDS.insert(2, {"id": "liminal/decide-many", "object": "model", "owned_by": "liminal", "created": 1798588800,
     "description": "As liminal/decide, for many reports per figure (e.g. several agents or many sources answering the "
                    "same question) with widely varying reliabilities; keeps the full evidence where liminal/decide buckets it. Same results on ordinary requests.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0001"}, "context_length": 65536,
     "supported_features": ["json_mode"]})


def _err(status: int, message: str, kind: str = "invalid_request_error", headers: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}},
                        headers=headers)


MEMORY = "/v1/memory"    # the memory endpoints share one rate limit per key


class RateLimiter:
    """Token bucket per key and kind of call: `rpm` requests a minute, refilled continuously, burst up to `rpm`.
    The defaults fit a small server (0.5 CPU answers about 7 decide calls a second); raise them on a larger one."""

    KINDS = {"liminal/decide": ("LIMINAL_RPM_DECIDE", "180"), "liminal/decide-1": ("LIMINAL_RPM_DECIDE", "180"),
             "liminal/decide-2": ("LIMINAL_RPM_DECIDE", "180"), "liminal/decide-many": ("LIMINAL_RPM_DECIDE", "180"),
             "liminal/documents": ("LIMINAL_RPM_DOCUMENTS", "60"),
             MEMORY: ("LIMINAL_RPM_MEMORY", "180")}

    def __init__(self):
        self.lock, self.buckets = threading.Lock(), {}

    def rpm(self, model: str) -> int:
        name, default = self.KINDS.get(model, ("", "0"))
        return int(os.environ.get(name, default) or 0)

    def take(self, who: str, model: str) -> tuple[bool, dict]:
        rpm = self.rpm(model)
        if rpm <= 0:
            return True, {}
        now, kind = time.monotonic(), self.KINDS[model][0]
        with self.lock:
            tokens, t = self.buckets.get((who, kind), (float(rpm), now))
            tokens = min(float(rpm), tokens + (now - t) * rpm / 60.0)
            ok = tokens >= 1.0
            if ok:
                tokens -= 1.0
            self.buckets[(who, kind)] = (tokens, now)
        reset = 0.0 if tokens >= 1.0 else (1.0 - tokens) * 60.0 / rpm
        headers = {"x-ratelimit-limit-requests": str(rpm), "x-ratelimit-remaining-requests": str(int(tokens)),
                   "x-ratelimit-reset-requests": f"{reset:.1f}s"}
        if not ok:
            headers["Retry-After"] = str(max(1, math.ceil(reset)))
        return ok, headers


_limiter = RateLimiter()


_billing_on = B.billing_on


def _caller(authorization: str | None) -> dict | None:
    """None = rejected. {"metered": False} = an env key (or open dev mode); {"metered": True, ...} = a prepaid key."""
    key = (authorization or "").removeprefix("Bearer ").strip()
    keys = [k.strip() for k in os.environ.get("LIMINAL_API_KEYS", "").split(",") if k.strip()]
    if key and key in keys:
        return {"metered": False}
    if _billing_on():
        acct = B.lookup(key) if key else None
        return {"metered": True, **acct} if acct and acct["active"] else None
    return {"metered": False} if not keys else None


def _authorised(authorization: str | None) -> bool:
    return _caller(authorization) is not None


def _last_user_text(messages: list) -> str:
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return c or ""
    return ""


def _json_from(text: str):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    return json.loads(t)


def _documents_request(text: str) -> DOC.DocumentsRequest:
    try:
        return DOC.DocumentsRequest(**_json_from(text))
    except (json.JSONDecodeError, TypeError):
        pass
    q = re.search(r"Question:\s*(.+?)(?:\n\s*Document\s*\d+\s*:|\Z)", text, re.S | re.I)
    docs = re.split(r"\n?\s*Document\s*\d+\s*:\s*", text, flags=re.I)[1:]
    if not q or not docs:
        raise ValueError('send JSON {"question": ..., "documents": [...]} or "Question: ..." followed by "Document 1: ..." blocks')
    return DOC.DocumentsRequest(question=q.group(1).strip(), documents=[d.strip() for d in docs if d.strip()])


def _documents_text(out: dict) -> str:
    ans = "; ".join(out["answers"])
    return f"{ans}\n\n[{out['trust']}] " + ("verified against the LLM reading all documents" if out.get("verified")
                                           else "decided by LIMINAL over per-document readings")


def _completion(model: str, content: str, result: dict, usage: dict) -> dict:
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": usage, "liminal": result}


def _stream(body: dict):
    base = {k: body[k] for k in ("id", "object", "created", "model")}
    base["object"] = "chat.completion.chunk"
    first = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": body["choices"][0]["message"]["content"]}, "finish_reason": None}]}
    last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": body["usage"], "liminal": body["liminal"]}
    yield f"data: {json.dumps(first)}\n\n"
    yield f"data: {json.dumps(last)}\n\n"
    yield "data: [DONE]\n\n"


@app.middleware("http")
async def _access_log(request: Request, call_next):
    """One JSON line per request (never the payload or the key itself), and an X-Request-ID on every reply."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.rid = rid
    t0 = time.perf_counter()
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        resp = _err(413, f"request body is larger than {MAX_BODY} bytes; split the request")
    else:
        try:
            resp = await call_next(request)
        except Exception:  # noqa: BLE001  last line of defence: a request id, never a stack trace, to the caller
            log.error(json.dumps({"rid": rid, "event": "unhandled", "trace": traceback.format_exc()[-2000:]}))
            resp = _err(500, f"internal error; quote request id {rid}", "api_error")
    resp.headers["x-request-id"] = rid
    auth = request.headers.get("authorization") or ""
    log.info(json.dumps({"ts": round(time.time(), 3), "rid": rid, "method": request.method, "path": request.url.path,
                         "status": resp.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1),
                         "key": hashlib.sha256(auth.encode()).hexdigest()[:8] if auth else None,
                         "model": getattr(request.state, "model", None)}))
    return resp


@app.get("/health")
def health():
    """Liveness: the process answers."""
    return {"ok": True, "models": [m["id"] for m in MODEL_CARDS]}


@app.get("/ready")
def ready():
    """Readiness: model files verified, decide engines loaded, and what liminal/documents needs."""
    upstream = bool(os.environ.get("LIMINAL_UPSTREAM_KEY") or os.environ.get("OPENROUTER_API_KEY"))
    database = True
    if DBL.url():
        try:
            with B.DB.read() as c:
                c.execute("SELECT 1").fetchone()
        except DBL.Unavailable:
            database = False
    body = {"ok": MODEL_STATUS.get("decide") == "ok" and database, "database": DBL.kind() if database else "unreachable", "model_files": MODEL_STATUS,
            "decide": True, "decide-2": _decide2_pool is not None, "engine_copies": COPIES,
            "documents_upstream_key": upstream, "billing": _billing_on()}
    return JSONResponse(body, status_code=200 if body["ok"] else 503)


@app.get("/skill.md")
def skill():
    """The LIMINAL skill (liminal_api/skill/liminal/SKILL.md): how an AI agent builds requests and acts on responses.
    No key needed, so an agent can fetch it before it has one configured."""
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse((Path(__file__).resolve().parent / "skill" / "liminal" / "SKILL.md").read_text(encoding="utf-8"),
                             media_type="text/markdown; charset=utf-8")


@app.get("/v1/models")
def models(authorization: str | None = Header(default=None)):
    if not _authorised(authorization):
        return _err(401, "invalid API key", "authentication_error")
    return {"object": "list", "data": MODEL_CARDS}


@app.get("/v1/usage")
def usage_endpoint(request: Request, response: Response, authorization: str | None = Header(default=None)):
    """Balance and usage by model: of the key sent, or (no key, signed in to the web app) of the whole account."""
    acct = AR.signed_in(request) if _billing_on() and not authorization else None
    if acct and not acct["must_change"]:
        response.headers["Cache-Control"] = "no-store"
        return {"metered": True, **AR.A.usage(acct["id"])}
    who = _caller(authorization)
    if who is None:
        return _err(401, "invalid API key", "authentication_error")
    if not who["metered"]:
        return {"metered": False}
    terms = B.memory_terms(who["key_hash"])
    return {"metered": True, **B.usage(who["key_hash"]), "memory": {
        "records": _mem().count(_mem_owner(authorization)), "max_records": terms["max_records"],
        "usd_per_1k_records": round(terms["record_usd"] * 1000, 6), "usd_per_1k_facts": round(terms["current_usd"] * 1000, 6)}}


_memory = None
_MEM_INIT = threading.Lock()


def _mem():
    global _memory
    with _MEM_INIT:
        if _memory is None:
            _memory = MEM.Memory()
    return _memory


def _mem_owner(authorization):
    return MEM.Memory.owner((authorization or "").removeprefix("Bearer ").strip())


def _mem_start(request, authorization):
    """(caller, rate-limit headers, None), or (None, None, the refusal)."""
    who = _caller(authorization)
    if who is None:
        return None, None, _err(401, "invalid API key", "authentication_error")
    limit_id = (authorization or "").removeprefix("Bearer ").strip() or (request.client.host if request.client else "anon")
    ok, headers = _limiter.take(limit_id, MEMORY)
    if not ok:
        return None, None, _err(429, f"rate limit reached for {MEMORY}: {_limiter.rpm(MEMORY)} requests per minute; "
                                     f"retry after {headers['Retry-After']}s", "rate_limit_error", headers)
    return who, headers, None


TOP_UP = "sign in and press Request credit on your dashboard, or ask whoever gave you this key"


def _mem_paid(request, who, what, units, work):
    """Run `work(terms)` for a caller and charge a prepaid key for it. Keys in LIMINAL_API_KEYS and a server without
    keys (local use) have no cap and pay nothing. Returns (result, charge headers); PermissionError = cannot pay."""
    if not who["metered"]:
        return work({"max_records": None}), {}
    terms = B.memory_terms(who["key_hash"])
    amount = units * terms[f"{what}_usd"]
    if amount and not B.can_afford(who["key_hash"], amount):
        raise PermissionError(f"insufficient credit: this call costs ${amount:.6f}; {TOP_UP}")
    out = work(terms)
    if not amount:
        return out, {}
    left = B.charge(who["key_hash"], f"liminal/memory-{what}", amount, 0.0, 0, False, False, getattr(request.state, "rid", ""),
                    geo.of(request), Counter(f["decision"] for f in out) if what == "current" else None)
    return out, {"x-liminal-charged-usd": f"{amount:.6f}", "x-liminal-credit-remaining-usd": f"{left:.6f}"}


async def _mem_body(request, model):
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, _err(400, "body must be JSON")
    try:
        return model.model_validate(body), None
    except ValidationError as e:
        return None, _err(400, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5]))


@app.post("/v1/memory/record")
async def memory_record(request: Request, authorization: str | None = Header(default=None)):
    """Record one fact {namespace, key, value, source, step?, quote?} or a batch {records: [...]}."""
    who, headers, refused = await run_in_threadpool(_mem_start, request, authorization)
    if refused:
        return refused
    try:
        raw = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _err(400, "body must be JSON")
    if isinstance(raw, dict) and "records" not in raw:
        raw = {"records": [raw]}
    try:
        batch = MEM.RecordBatch.model_validate(raw)
    except ValidationError as e:
        return _err(400, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5]))
    owner, m = _mem_owner(authorization), await run_in_threadpool(_mem)
    try:
        ids, charged = await run_in_threadpool(_mem_paid, request, who, "record", len(batch.records),
                                               lambda terms: m.record(owner, batch, terms["max_records"]))
    except PermissionError as e:
        return _err(402, str(e), "insufficient_quota", headers)
    except MEM.MemoryFull as e:
        return _err(409, f"{e}. Forget what you no longer need (DELETE /v1/memory) or ask the operator for more", "memory_full", headers)
    return JSONResponse({"recorded": len(ids), "ids": ids}, headers={**headers, **charged})


@app.post("/v1/memory/current")
async def memory_current(request: Request, authorization: str | None = Header(default=None)):
    """{namespace, keys: [...], as_of?} -> the current value of each key, `trust` / `check` / `unknown`, and why."""
    who, headers, refused = await run_in_threadpool(_mem_start, request, authorization)
    if refused:
        return refused
    q, bad = await _mem_body(request, MEM.CurrentQuery)
    if bad:
        return bad
    owner, m = _mem_owner(authorization), await run_in_threadpool(_mem)
    try:
        out, charged = await run_in_threadpool(_mem_paid, request, who, "current", len(q.keys),
                                               lambda terms: [m.current(owner, q.namespace, k, q.as_of) for k in q.keys])
    except PermissionError as e:
        return _err(402, str(e), "insufficient_quota", headers)
    return JSONResponse({"namespace": q.namespace, "facts": out}, headers={**headers, **charged})


@app.get("/v1/memory/history")
def memory_history(request: Request, response: Response, namespace: str = "default", key: str = "",
                   authorization: str | None = Header(default=None)):
    """Every record of one fact (the newest 400). Free."""
    who, headers, refused = _mem_start(request, authorization)
    if refused:
        return refused
    response.headers.update(headers)
    if not key:
        return _err(400, "'key' is required")
    return {"namespace": namespace, "key": key, "records": _mem().history(_mem_owner(authorization), namespace, key)}


@app.delete("/v1/memory")
def memory_forget(request: Request, response: Response, namespace: str = "default", key: str = "",
                  authorization: str | None = Header(default=None)):
    """Forget one key, or the whole namespace when no key is given. Free, so a full or unpaid memory can be emptied."""
    who, headers, refused = _mem_start(request, authorization)
    if refused:
        return refused
    response.headers.update(headers)
    return {"deleted": _mem().forget(_mem_owner(authorization), namespace, key or None)}


@app.post("/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(default=None)):
    who = await run_in_threadpool(_caller, authorization)
    if who is None:
        return _err(401, "invalid API key", "authentication_error")
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _err(400, "body must be JSON")
    if not isinstance(body, dict):
        return _err(400, "body must be a JSON object with 'model' and 'messages'")
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        return _err(400, "'messages' must be a non-empty list of {role, content} objects")
    model = (body.get("model") or "").removeprefix("liminal:")
    request.state.model = model
    limit_id = (authorization or "").removeprefix("Bearer ").strip() or (request.client.host if request.client else "anon")
    allowed, rl_headers = _limiter.take(limit_id, model)
    if not allowed:
        return _err(429, f"rate limit reached for {model}: {_limiter.rpm(model)} requests per minute; "
                         f"retry after {rl_headers['Retry-After']}s", "rate_limit_error", rl_headers)
    text = _last_user_text(body.get("messages"))
    want_json = (body.get("response_format") or {}).get("type") in ("json_object", "json_schema")
    approx = lambda s: max(1, len(s) // 4)  # noqa: E731
    byok_key = request.headers.get("x-upstream-key")
    byok = bool(byok_key) and model == "liminal/documents"
    bill: dict = {}

    def afford(documents: int, verify: bool):
        """Price the call before it runs; raise when a prepaid key cannot cover it (nothing is spent)."""
        if who["metered"]:
            est = B.price(model, documents, verify, byok)
            if not B.can_afford(who["key_hash"], est):
                raise PermissionError(f"insufficient credit: this call costs ${est:.5f}; {TOP_UP}")
            bill.update(estimate=est, documents=documents, verify=verify)
    try:
        if model in DECIDE:
            eng = DECIDE[model]()
            if eng is None:
                return _err(404, f"{model} is not installed on this server (models/api/decide2_liminal.pt missing)", "not_found_error")
            spec = _json_from(text)
            if not isinstance(spec, dict):
                raise TypeError("not an object")
            req = D.DecideRequest(**spec)
            await run_in_threadpool(afford, 0, False)
            result = {**(await run_in_threadpool(_run_decide, eng, req)), "model": model}
            content = json.dumps(result)
            usage = {"prompt_tokens": approx(text), "completion_tokens": approx(content), "total_tokens": approx(text) + approx(content)}
        elif model == "liminal/documents":
            req = _documents_request(text)
            await run_in_threadpool(afford, len(req.documents), req.verify)
            docs = await run_in_threadpool(_documents_engine)
            up = DOC.Upstream(key=byok_key, base=request.headers.get("x-upstream-base"),
                              model=request.headers.get("x-upstream-model")) if byok else None
            result = await run_in_threadpool(lambda: docs.answer(req, up=up))
            content = json.dumps({k: result[k] for k in ("answers", "trust")}) if want_json else _documents_text(result)
            u = result["usage"]
            usage = {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                     "total_tokens": u["prompt_tokens"] + u["completion_tokens"], "upstream_cost_usd": u["cost"]}
        else:
            return _err(404, f"unknown model {body.get('model')!r}; available: {[m['id'] for m in MODEL_CARDS]}", "not_found_error")
    except PermissionError as e:
        return _err(402, str(e), "insufficient_quota", rl_headers)
    except (json.JSONDecodeError, TypeError):
        return _err(400, "the last user message must be JSON for this model (a ```json block is fine)")
    except ValidationError as e:
        return _err(422, "request does not match the schema: " + "; ".join(
            f"{'.'.join(str(x) for x in er['loc']) or 'request'}: {er['msg']}" for er in e.errors()[:5]))
    except ValueError as e:
        return _err(400, str(e))
    except DBL.Unavailable:
        raise
    except Exception as e:  # noqa: BLE001
        rid = getattr(request.state, "rid", "?")
        if model == "liminal/documents" and isinstance(e, (httpx.HTTPError, TimeoutError, ConnectionError)):
            return _err(502, f"the upstream reader model failed: {type(e).__name__}; retry (request id {rid})", "api_error")
        log.error(json.dumps({"rid": rid, "event": "engine_error", "model": model, "trace": traceback.format_exc()[-2000:]}))
        return _err(500, f"internal error in {model}; quote request id {rid}", "api_error")
    if bill:
        upstream = float(usage.get("upstream_cost_usd") or 0.0)
        amount = B.final_charge(bill["estimate"], 0.0 if byok else upstream, byok)
        left = await run_in_threadpool(B.charge, who["key_hash"], model, amount, 0.0 if byok else upstream, bill["documents"],
                                       bill["verify"], byok, getattr(request.state, "rid", ""), geo.of(request),
                                       Counter(d["trust"] for d in result["decisions"]) if model in DECIDE else Counter([result["trust"]]))
        usage["charged_usd"] = round(amount, 6)
        rl_headers = {**rl_headers, "x-liminal-charged-usd": f"{amount:.6f}", "x-liminal-credit-remaining-usd": f"{left:.6f}"}
    if byok:
        usage["upstream_billed_to"] = "caller"
    out = _completion(body.get("model"), content, result, usage)
    if body.get("stream"):
        return StreamingResponse(_stream(out), media_type="text/event-stream", headers=rl_headers)
    return JSONResponse(out, headers=rl_headers)


@app.exception_handler(DBL.Unavailable)
def _database_down(request: Request, e: DBL.Unavailable):
    return _err(503, str(e), "api_error", {"Retry-After": "5"})


app.state.memory = _mem
app.state.engines = {"decide": lambda: _default_decide_pool, "decide-1": lambda: _decide_pool, **({"decide-2": lambda: _decide2_pool} if _decide2_pool else {}),
                     **({"decide-many": lambda: _decide_many_pool} if _decide_many_pool else {}),   # for quality checks
                     "memory": _mem, "documents": _documents_engine}
AR.install(app)   # accounts for the web app: /v1/auth/*, /v1/account/*
app.include_router(demo.router, include_in_schema=False)   # the public demo page's fixed examples: /v1/demo/*


# --- The web app (site/, React). Registered last, so every API route above wins. -------------------------------------
# `npm run build` in site/ writes site/dist; the Docker image builds it. /assets/* are the built files; any other GET
# that is not an API path returns that page's HTML (/dashboard -> dashboard.html), or the "not found" page with status 404.
SITE_DIST = Path(os.environ.get("LIMINAL_SITE_DIST", str(ROOT / "site" / "dist")))
_API_PATHS = ("v1/", "v1", "health", "ready", "skill.md", "docs", "redoc", "openapi.json")
if (SITE_DIST / "index.html").is_file():
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    if (SITE_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=SITE_DIST / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)     # link previews ask with HEAD
    def web_app(path: str):
        if path.startswith(_API_PATHS):
            return _err(404, f"no such endpoint: /{path}", "not_found_error")
        f = (SITE_DIST / path).resolve()
        if path and f.is_file() and SITE_DIST.resolve() in f.parents:   # a file in dist (favicon, robots.txt, ...)
            return FileResponse(f)
        page = (SITE_DIST / f"{path.strip('/')}.html").resolve()        # the build writes one HTML file per page (site/tools/prerender.ts)
        if path and page.is_file() and SITE_DIST.resolve() in page.parents:
            return FileResponse(page)
        if path and (SITE_DIST / "404.html").is_file():
            return FileResponse(SITE_DIST / "404.html", status_code=404)
        return FileResponse(SITE_DIST / "index.html")

