# LIMINAL API

An OpenAI-compatible model provider. Any OpenAI client, or a gateway such as Cencori or OpenRouter, calls it with a
base URL and a model name. Nothing in it is specific to one customer.

## Models (POST /v1/chat/completions)

| model | send (last user message) | get back |
|---|---|---|
| `liminal/decide` | JSON: `quantities` (optional), `claims` (quantity, value, source, source_type or reliability, evidence_id, as_of), `checks` (optional sums/differences) | the value to believe per quantity, confidence, `trust`/`check`, every candidate with the claims behind it |
| `liminal/documents` | JSON `{"question", "documents": [...], "verify": false}` or plain text `Question: ...` then `Document 1: ...` | the answer(s), `trust`/`check`, candidates with the documents behind them, what each document said |

Results are in `choices[0].message.content`, and the full structured result in the top-level `liminal` field.
`stream: true` is supported (one content chunk, then `[DONE]`). `GET /v1/models` lists both models; `GET /health`.

`source_type` reliabilities (override with `reliability`, 0-1): official / government / regulator / audited 0.90;
international / research / filing / invoice 0.72; news / industry / survey 0.59; company / marketplace / blog /
unknown 0.43; social / forum / rumour / assumed 0.29.

Measured (see results/confidence_edges_v2/SUMMARY.md):
- `decide` reproduces the workspace model through the API: 96.6% of quantities right on its test worlds.
  "trust" answers (about 80%) were right 99% of the time, "check" answers 86%.
- On conflicting-figure problems, DeepSeek + LIMINAL beat DeepSeek alone by 19-32 points at 85-96% lower cost.
- `documents`: on RAMDocs it matched DeepSeek alone at about 1/6 the cost.
- Don't use it for chains of certain facts: there the LLM alone is as good or better.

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
