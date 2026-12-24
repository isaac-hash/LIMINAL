"""Accounts-payable demo: upload an order's paperwork, get the amount to pay and what needs a human.

    python -m uvicorn ap.app:app --port 8090        (from demos/accounts_payable)

Environment:
  OPENROUTER_API_KEY   key for the reader model (reads text, PDFs and photos). Never put it in code or chat.
  AP_READER_MODEL      default deepseek/deepseek-v4.1-flash
  LIMINAL_BASE_URL     e.g. http://127.0.0.1:8088/v1 to call your LIMINAL API like a customer;
                       unset = use the LIMINAL engine in this repo directly
  LIMINAL_API_KEY      key for your LIMINAL API, if it requires one
"""
from __future__ import annotations

import concurrent.futures as cf, hashlib, json, os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from . import extract as X, reconcile as R, standard as S

HERE = Path(__file__).resolve().parents[1]
CACHE = HERE / ".cache"; CACHE.mkdir(exist_ok=True)
SAMPLES = HERE / "samples" / "orders"
MAX_FILES, MAX_BYTES = 10, 8 * 1024 * 1024

app = FastAPI(title="LIMINAL accounts-payable demo")


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("AP_READER_KEY")
    if not k:
        env = Path(os.environ.get("LIMINAL_ENV", "")) if os.environ.get("LIMINAL_ENV") else None
        if env and env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    k = line.split("=", 1)[1].strip().strip('"')
    if not k:
        raise HTTPException(500, "Set OPENROUTER_API_KEY (or LIMINAL_ENV pointing at a .env) before starting the demo.")
    return k


def _read(name: str, data: bytes, kind: str | None) -> dict:
    """Extract one document, cached by content so re-running a sample costs nothing."""
    h = hashlib.sha256(data + f"|{kind}|{X.LLM_MODEL}|v3".encode()).hexdigest()[:24]
    f = CACHE / f"{h}.json"
    if f.exists():
        out = json.loads(f.read_text()); out["cost"] = 0.0; out["cached"] = True
        return out
    out = X.extract(X.load(name, data, kind), _key())
    f.write_text(json.dumps(out))
    return out


def _run(files: list[tuple[str, bytes, str | None]], reliability: dict | None = None, use_liminal: bool = True) -> dict:
    with cf.ThreadPoolExecutor(min(6, len(files))) as ex:
        docs = list(ex.map(lambda t: _read(*t), files))
    std = S.match(docs)
    lim = R.report(docs, reliability) if use_liminal else None
    return {"standard": std, "liminal": lim, "outcome": combine(std, lim, docs),
            "documents": R._doc_summary(docs), "reader_cost_usd": round(sum(d.get("cost", 0) for d in docs), 5)}


def combine(std: dict, lim: dict | None, docs: list[dict]) -> dict:
    """The two places LIMINAL plugs into a standard AP process (see eval/RESULTS.md):
    - a held invoice is cleared only if LIMINAL trusts every figure (then its amount is paid);
    - an approved invoice is held if LIMINAL disagrees with what the rules would pay or flags any figure."""
    approved = std["verdict"] in S.APPROVE
    inv = next((d for d in docs if d["doc_type"] == "invoice"), {})
    billed = sum((l["qty"] or 0) * (l["unit_price"] or 0) for l in inv.get("lines", []))
    if lim is None or not lim.get("lines"):
        return {"decision": "pay" if approved else "hold", "by": "standard rules", "amount": std["amount_released"],
                "why": "Standard three-way match." + ("" if lim is None else " LIMINAL had no figures to weigh.")}
    if approved:
        if lim["lane"] == "auto-approve" and lim["amount_to_pay"] is not None and abs(lim["amount_to_pay"] - billed) < 1:
            return {"decision": "pay", "by": "standard rules, confirmed by LIMINAL", "amount": std["amount_released"],
                    "why": "The rules approve it and LIMINAL agrees with every figure."}
        return {"decision": "hold", "by": "LIMINAL audit", "amount": None,
                "why": "The rules would pay, but LIMINAL disagrees or is unsure about a figure: "
                       + ("; ".join(lim["flags"][:2]) or f"its amount is {lim['amount_to_pay']:,.0f} vs billed {billed:,.0f}.")}
    if lim["lane"] == "auto-approve":
        return {"decision": "pay", "by": "cleared by LIMINAL", "amount": lim["amount_to_pay"],
                "why": "The rules held it; the other paperwork settles every figure with high confidence. "
                       + (lim.get("summary") or "")}
    return {"decision": "hold", "by": "standard rules (LIMINAL could not clear it)", "amount": None,
            "why": "Held by the rules; LIMINAL is not confident enough to clear it."}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/samples")
def samples():
    out = []
    for d in sorted(p for p in SAMPLES.iterdir() if p.is_dir()):
        meta = json.loads((d / "order.json").read_text())
        out.append({"id": d.name, "title": meta["title"], "story": meta["story"],
                    "files": [{"name": f["file"], "kind": f["kind"]} for f in meta["files"]]})
    return out


@app.get("/api/samples/{sid}/{fname}")
def sample_file(sid: str, fname: str):
    p = (SAMPLES / sid / fname).resolve()
    if SAMPLES.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/samples/{sid}/match")
def match_sample(sid: str, liminal: bool = True):
    d = (SAMPLES / sid).resolve()
    if SAMPLES.resolve() not in d.parents or not (d / "order.json").exists():
        raise HTTPException(404)
    meta = json.loads((d / "order.json").read_text())
    rep = _run([(f["file"], (d / f["file"]).read_bytes(), f["kind"]) for f in meta["files"]], use_liminal=liminal)
    rep["expected"] = meta.get("expected")
    return rep


@app.post("/api/match")
async def match(files: list[UploadFile] = File(...), kinds: str = Form("[]"), reliability: str = Form("{}"),
                liminal: bool = Form(True)):
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(400, f"Send 1 to {MAX_FILES} documents.")
    try:
        kinds_l = json.loads(kinds); rel = {k: float(v) for k, v in json.loads(reliability).items()
                                            if k in R.RELIABILITY and 0 < float(v) < 1}
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "kinds must be a JSON list and reliability a JSON object") from None
    got = []
    for i, f in enumerate(files):
        data = await f.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{f.filename} is over 8 MB")
        k = kinds_l[i] if i < len(kinds_l) and kinds_l[i] in X.DOC_TYPES else None
        got.append((f.filename or f"doc{i}", data, k))
    try:
        return _run(got, rel, use_liminal=liminal)
    except (ValueError, RuntimeError) as e:
        return JSONResponse({"error": str(e)}, status_code=422)
