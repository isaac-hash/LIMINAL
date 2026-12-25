# LIMINAL API

An OpenAI-compatible model provider. Any OpenAI client, or a gateway such as Cencori or OpenRouter, calls it with a
base URL and a model name. Nothing in it is specific to one customer.

## Models (POST /v1/chat/completions)

| model | send (last user message) | get back |
|---|---|---|
| `liminal/decide` | JSON: `quantities` (optional), `claims` (quantity, value, source, source_type or reliability, evidence_id, as_of), `checks` (optional sums/differences) | the value to believe per quantity, confidence, `trust`/`check`, every candidate with the claims behind it |
| `liminal/decide-2` | same as `liminal/decide` | same as `liminal/decide`, plus long chains of linked checks (see below) |
| `liminal/documents` | JSON `{"question", "documents": [...], "verify": false}` or plain text `Question: ...` then `Document 1: ...` | the answer(s), `trust`/`check`, candidates with the documents behind them, what each document said |

Results are in `choices[0].message.content`, and the full structured result in the top-level `liminal` field.
`stream: true` is supported (one content chunk, then `[DONE]`). `GET /v1/models` lists the models; `GET /health`.
Every decide result names the `model` that answered and, per quantity, the reasoning `steps` it used.

### Which decide model

- `liminal/decide` (also `liminal/decide-1`, a pinned name that will never change): the first model; every published
  number so far was measured on it. Default for now.
- `liminal/decide-2`: trained also on long chains of cross-checks, with a per-step reach probe (SUMMARY.md AH).
  - **Long chains:** exact in tests to 32 linked figures, against about 4-8 for `decide`. Up to 48 figures can be
    linked in one group.
  - **Ordinary requests:** the same answers as `decide`. It is a little more cautious: on 150 accounts-payable orders
    it labelled 86.1% of figures `trust` against 87.7%, with the same 4 `trust` errors.
  - **Latency (laptop VM, HTTP round trip):** 12 ms on an ordinary request vs 16 ms; 66 ms on a 20-link chain vs
    116 ms.
  - Same price and rate limit. It will become the default (`liminal/decide`) once more training seeds and a
    real-data benchmark agree; `liminal/decide-1` will keep the first model.
- Steps: both choose reasoning steps from the longest chain of linked checks in a request: `decide` uses
  max(12, 8 per link), up to 96; `decide-2` uses max(12, 3 per link), up to 160.

`source_type` reliabilities (override with `reliability`, 0-1): official / government / regulator / audited 0.90;
international / research / filing / invoice 0.72; news / industry / survey 0.59; company / marketplace / blog /
unknown 0.43; social / forum / rumour / assumed 0.29.

Measured (see results/confidence_edges_v2/SUMMARY.md):
- `decide` reproduces the workspace model through the API: 96.6% of quantities right on its test worlds.
  "trust" answers (about 80%) were right 99% of the time, "check" answers 86%.
- On conflicting-figure problems, DeepSeek + LIMINAL beat DeepSeek alone by 19-32 points at 85-96% lower cost.
- `documents`: on RAMDocs it matched DeepSeek alone at about 1/6 the cost.
- Don't use it for chains of certain facts: there the LLM alone is as good or better.

## Latency (measured 2026-12-23, laptop VM, 4 cores, 2 torch threads; HTTP round trip on localhost)

| request | p50 | p95 |
|---|---|---|
| `decide`, 3 claims | 13 ms | 20 ms |
| `decide`, 60 claims (12 quantities) | 19 ms | 23 ms |
| `decide`, 200 claims (40 quantities) | 59 ms | 78 ms |
| `decide`, 500 claims (100 quantities) | 154 ms | 160 ms |
| `documents`, 5 / 12 / 24 documents | 0.8 / 1.0 / 1.3 s | up to 2.5 s |
| `documents`, 5 documents, `verify: true` | 4.5 s | up to 13 s |

`documents` time is the upstream LLM reading the documents in parallel (up to 24 at once); upstream cost was
$0.11 / $0.27 / $0.53 per 1,000 requests for 5 / 12 / 24 documents, and about $0.30-0.35 per 1,000 with `verify`.
Raw numbers: `examples/latency_*.json`.

## Rate limits

Per API key and model, a token bucket: `LIMINAL_RPM_DECIDE` (default 600 requests a minute) and
`LIMINAL_RPM_DOCUMENTS` (default 60); 0 turns a limit off. Every response carries `x-ratelimit-limit-requests`,
`x-ratelimit-remaining-requests` and `x-ratelimit-reset-requests`; over the limit you get HTTP 429
(`rate_limit_error`) with `Retry-After` in seconds. Limits live in memory per process: behind several workers or a
gateway, set the gateway's limits too.

## Billing, bring-your-own-key, deployment

Prepaid credits per key (`LIMINAL_BILLING=1`, admin CLI `python -m liminal_api.admin`), HTTP 402 before any upstream
spend, `GET /v1/usage`, BYOK headers for `liminal/documents`: see `liminal_api/billing.py`. VPS deployment with Docker
and automatic HTTPS (Caddy): `deploy/DEPLOY.md`.

## Examples (`examples/`, each runs against a live server)

`01_decide.py` pick a figure; `02_checks.py` worked `sum` and `product` checks (three-way match, market size);
`03_trust_gated.py`; `04_audit_only.py`; `05_cascade.py` (cheap LLM + LIMINAL, frontier only on disagreement);
`06_documents.py`; `07_scope_tagging.py` (tag what each figure counts, drop mismatches in code, then decide).
Set `LIMINAL_BASE_URL`, `LIMINAL_API_KEY`, and `OPENROUTER_API_KEY` for the examples that call an LLM.

## Run it (Windows, from the LIMINAL folder)

```
pip install fastapi uvicorn httpx torch pydantic
set LIMINAL_API_KEYS=pick-a-long-random-key
set OPENROUTER_API_KEY=...            (only needed for liminal/documents; or set LIMINAL_UPSTREAM_KEY)
python -m uvicorn liminal_api.app:app --host 127.0.0.1 --port 8088
```

Call it like any OpenAI-compatible API:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="pick-a-long-random-key")
r = c.chat.completions.create(model="liminal/decide", messages=[{"role": "user", "content": json.dumps({
    "claims": [{"quantity": "smes_lagos", "value": 3329156, "source": "SMEDAN/NBS 2021", "source_type": "official"},
               {"quantity": "smes_lagos", "value": 11000000, "source": "a blog", "source_type": "blog"}]})}])
print(r.choices[0].message.content)
```

Tests: `python -m pytest tests/test_liminal_api.py -q` (no network needed).
Model files: `models/api/` (built by `python -m liminal_api.build_models`). The documents model was trained on
all of RAMDocs, so it must not be scored on RAMDocs again.
