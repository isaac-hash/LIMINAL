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
"""
from __future__ import annotations

import json, os, re, time, uuid
from pathlib import Path

import torch
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from liminal_api import decide as D
from liminal_api import documents as DOC

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "api"
torch.set_num_threads(int(os.environ.get("LIMINAL_THREADS", "2")))

app = FastAPI(title="LIMINAL API", version="0.1.0")
_decide = D.Engine(MODELS / "decide_liminal.pt")
_documents = None  # loaded on first use (needs no upstream key until called)

MODEL_CARDS = [
    {"id": "liminal/decide", "object": "model", "owned_by": "liminal", "created": 1798000000,
     "description": "Pick the value to believe for each quantity from conflicting, sourced claims; trust label + audit trail.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0001"}, "context_length": 65536,
     "supported_features": ["json_mode"]},
    {"id": "liminal/documents", "object": "model", "owned_by": "liminal", "created": 1798000000,
     "description": "Answer a question from documents that may disagree: an LLM reads each document, LIMINAL decides.",
     "pricing": {"prompt": "0", "completion": "0", "request": "0.0005"}, "context_length": 131072,
     "supported_features": ["json_mode"]},
]


def _err(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}})


def _authorised(authorization: str | None) -> bool:
    keys = [k.strip() for k in os.environ.get("LIMINAL_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        return True
    return bool(authorization) and authorization.removeprefix("Bearer ").strip() in keys


def _last_user_text(messages: list) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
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


@app.get("/health")
def health():
    return {"ok": True, "models": [m["id"] for m in MODEL_CARDS]}


@app.get("/v1/models")
def models(authorization: str | None = Header(default=None)):
    if not _authorised(authorization):
        return _err(401, "invalid API key", "authentication_error")
    return {"object": "list", "data": MODEL_CARDS}


@app.post("/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(default=None)):
    global _documents
    if not _authorised(authorization):
        return _err(401, "invalid API key", "authentication_error")
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return _err(400, "body must be JSON")
    model = (body.get("model") or "").removeprefix("liminal:")
    text = _last_user_text(body.get("messages"))
    want_json = (body.get("response_format") or {}).get("type") in ("json_object", "json_schema")
    approx = lambda s: max(1, len(s) // 4)  # noqa: E731
    try:
        if model == "liminal/decide":
            req = D.DecideRequest(**_json_from(text))
            result = _decide.decide(req)
            content = json.dumps(result)
            usage = {"prompt_tokens": approx(text), "completion_tokens": approx(content), "total_tokens": approx(text) + approx(content)}
        elif model == "liminal/documents":
            req = _documents_request(text)
            if _documents is None:
                _documents = DOC.Engine(MODELS / "documents_liminal.pt")
            result = _documents.answer(req)
            content = json.dumps({k: result[k] for k in ("answers", "trust")}) if want_json else _documents_text(result)
            u = result["usage"]
            usage = {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                     "total_tokens": u["prompt_tokens"] + u["completion_tokens"], "upstream_cost_usd": u["cost"]}
        else:
            return _err(404, f"unknown model {body.get('model')!r}; available: {[m['id'] for m in MODEL_CARDS]}", "not_found_error")
    except (json.JSONDecodeError, TypeError):
        return _err(400, "the last user message must be JSON for this model (a ```json block is fine)")
    except ValidationError as e:
        return _err(422, "request does not match the schema: " + "; ".join(
            f"{'.'.join(str(x) for x in er['loc'])}: {er['msg']}" for er in e.errors()[:5]))
    except ValueError as e:
        return _err(400, str(e))
    except Exception as e:  # noqa: BLE001  upstream failures etc.
        return _err(502, f"upstream or engine error: {type(e).__name__}: {str(e)[:200]}", "api_error")
    out = _completion(body.get("model"), content, result, usage)
    if body.get("stream"):
        return StreamingResponse(_stream(out), media_type="text/event-stream")
    return out
