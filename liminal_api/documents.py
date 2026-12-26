"""liminal/documents: answer a question from documents that may disagree.

An upstream LLM (default DeepSeek via OpenRouter) reads ONE document per call and extracts {answer, entity};
the executor builds the evidence graph (documents, candidate answers, near-copy and same-entity links); LIMINAL
marks each candidate answer true or false. With verify=true the LLM also answers from all documents at once:
if the two agree the answer is labelled "trust", otherwise "check" (measured on RAMDocs: agreeing answers were
right 78% of the time, disagreeing ones about a third of the time).
"""
from __future__ import annotations

import concurrent.futures as cf, json, os, sys, time
from pathlib import Path

import httpx
import torch
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import ramdocs_exp as X  # noqa: E402
import ramdocs_llm as RL  # noqa: E402
from src.data.ramdocs_graph import build, match, parse_json  # noqa: E402

THRESHOLD = json.loads((ROOT / "models/api/manifest.json").read_text())["documents"]["threshold"]
MAX_DOCS = 24  # the reasoner's graphs hold up to 32 nodes (documents + candidate answers)


class DocumentsRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    documents: list[str] = Field(min_length=1, max_length=MAX_DOCS)
    verify: bool = False


def upstream_key() -> str:
    for name in ("LIMINAL_UPSTREAM_KEY", "OPENROUTER_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    env = Path(os.environ.get("LIMINAL_ENV", str(ROOT / "_confidence_exp" / ".env")))
    for alt in (env, Path.home() / "mnt/LIMINAL/_confidence_exp/.env"):
        if alt.exists():
            for line in open(alt, encoding="utf-8-sig"):
                if line.strip().startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("no upstream key: set LIMINAL_UPSTREAM_KEY (or OPENROUTER_API_KEY)")


class Upstream:
    def __init__(self, key: str | None = None, base: str | None = None, model: str | None = None):
        """key/base/model override the server's own upstream (bring-your-own-key calls)."""
        self.key = key
        self.base = (base or os.environ.get("LIMINAL_UPSTREAM_BASE", "https://openrouter.ai/api/v1")).rstrip("/")
        self.model = model or os.environ.get("LIMINAL_UPSTREAM_MODEL", "deepseek/deepseek-v4.1-flash")
        self.http = httpx.Client(timeout=float(os.environ.get("LIMINAL_UPSTREAM_TIMEOUT", "120")))

    def chat(self, messages, json_mode=False, reasoning=None, max_tokens=4000):
        body = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "usage": {"include": True}}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning is not None:
            body["reasoning"] = {"enabled": bool(reasoning)}
        r = self.http.post(f"{self.base}/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {self.key or upstream_key()}", "X-Title": "LIMINAL API"})
        r.raise_for_status()
        j = r.json(); u = j.get("usage", {}) or {}
        return j["choices"][0]["message"].get("content") or "", u


class Engine:
    def __init__(self, path: Path, upstream: Upstream | None = None):
        self.model = X.Net("liminal")
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()
        self.up = upstream or Upstream()

    def extract(self, r: dict, up: Upstream | None = None) -> tuple[list, dict]:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        up = up or self.up

        def one(d):
            text, u = up.chat(RL.doc_msgs(r, d), json_mode=True, reasoning=False, max_tokens=200)
            return parse_json(text), u
        with cf.ThreadPoolExecutor(min(24, len(r["documents"]))) as ex:
            outs = list(ex.map(one, r["documents"]))
        for _, u in outs:
            usage["prompt_tokens"] += u.get("prompt_tokens", 0); usage["completion_tokens"] += u.get("completion_tokens", 0)
            usage["cost"] += float(u.get("cost") or 0)
        return [o for o, _ in outs], usage

    def answer(self, req: DocumentsRequest, extracted: list | None = None, up: Upstream | None = None) -> dict:
        t0 = time.time()
        up = up or self.up
        r = {"question": req.question, "documents": [{"text": t} for t in req.documents], "gold_answers": []}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        if extracted is None:
            extracted, usage = self.extract(r, up)
        g = build(r, extracted)
        g = {"r": r, "mk": "api", **g}
        if g["cands"]:
            p = X.predict(self.model, [g])[0]
            answers = X.answers(g, p, THRESHOLD)
        else:
            p, answers = [], []
        out = {"answers": answers or ["unknown"], "trust": "check", "verified": False,
               "candidates": [{"answer": c["text"], "probability": round(float(pp), 4),
                               "documents": [i + 1 for i in c["docs"]]} for c, pp in zip(g["cands"], p)],
               "per_document": [{"document": i + 1, "answer": (e or {}).get("answer"), "about": (e or {}).get("entity")}
                                for i, e in enumerate(extracted)]}
        if req.verify:
            text, u = up.chat(RL.concat_msgs(r), reasoning=True, max_tokens=12000)
            for k in ("prompt_tokens", "completion_tokens"):
                usage[k] += u.get(k, 0)
            usage["cost"] += float(u.get("cost") or 0)
            alone = RL.parse_final(text) or []
            agree = len(alone) == len(answers) and all(any(match(a, b) for b in alone) for a in answers)
            out.update(verified=True, llm_alone_answers=alone or ["unknown"], trust="trust" if agree else "check")
            if not agree and alone:
                out["answers"] = alone  # on disagreement the LLM-alone answer was slightly more often right
                out["note"] = "LIMINAL and the LLM disagreed; returning the LLM's answer, labelled check"
        out["usage"] = {**usage, "cost": round(usage["cost"], 6)}
        out["latency_s"] = round(time.time() - t0, 2)
        out["engine"] = "liminal-documents-v1"
        return out
