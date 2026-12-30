---
name: liminal
description: Use the LIMINAL API to decide which value to believe from conflicting sourced figures (liminal/decide), answer a question from documents that disagree (liminal/documents), or keep agent memory that knows when a fact changed and when it is safe to act on it (/v1/memory). Covers how to build each request and how to act on each response.
---

# LIMINAL API

LIMINAL decides between conflicting claims and says whether its answer is safe to act on:
`trust` (act on it), `check` (confirm first), or for memory `unknown` (nothing recorded).
Base URL: `https://liminal.stackshift.cloud`, written `$LIMINAL_URL` below (OpenAI clients: add `/v1`). Every call except `/health` and `/ready`:
`Authorization: Bearer $LIMINAL_API_KEY`, JSON body. Keep the key in the environment; never print or log it.

## Pick the endpoint

| You have | Use |
|---|---|
| Several figures for the same quantity from sources of different reliability (prices, counts, totals, rates) | `POST /v1/chat/completions`, model `liminal/decide` |
| Long chains of linked figures (A = B + C, C = D - E, ...; tested to 40 links) | same, model `liminal/decide` (`liminal/decide-2` also works and is kept for callers who pinned it) |
| Results that must never change between releases | same, model `liminal/decide-1` (the first decide model, pinned; since 2026-12-29 `liminal/decide` is one model for many reports and long chains; `liminal/decide-many` is the many-report model without the chain training) |
| A question and several documents that may disagree | same, model `liminal/documents` |
| An agent working over many steps that must know the current state of things (test status, config, user preferences, decisions) | `/v1/memory/record` while working, `/v1/memory/current` before acting |

Do not use LIMINAL for a chain of facts that are all certain: there an LLM alone is as good.

## 1. liminal/decide, decide-many, decide-1 and decide-2

OpenAI-compatible. Put the request JSON **as a string** in the last user message:

```python
import json, os, httpx
req = {"quantities": [...], "claims": [...], "checks": [...], "bounds": [...]}
r = httpx.post(f"{os.environ['LIMINAL_URL']}/v1/chat/completions",
               headers={"Authorization": f"Bearer {os.environ['LIMINAL_API_KEY']}"},
               json={"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(req)}]},
               timeout=60)
r.raise_for_status()
result = r.json()["liminal"]          # structured result; choices[0].message.content is the same as text
```

### Build the request

- **claims** (required, 1-2,000): one per figure you found. `{"quantity": "<id>", "value": <number>, "source": "<who said it>",
  "source_type": "<type>"}`. Optional: `evidence_id` (your pointer back to the document), `as_of` ("2024-05"), `scope`, `group`.
  - Give claims that are not independent the same `group` (the same model asked twice, several sites copying one
    report): agreeing claims in one group count once. All of them are still cited.
  - One claim per source per figure. Do not average, round together or drop figures yourself: send them all.
  - `value` must be a plain number (no "N", "%", "m"). Convert units first: 1.2m -> 1200000. Percentages as numbers (12.5).
  - Do not invent a figure to fill a gap. If no source gives it, leave it out.
- **source_type** sets reliability. Pick the closest:
  - official, government, regulator, audited (0.90)
  - international, research, filing, invoice (0.72)
  - news, industry, survey (0.59)
  - company, marketplace, blog, unknown (0.43)
  - social, forum, rumour, assumed (0.29)
  Use `"reliability": 0.0-1.0` instead only when you have a measured reliability. A figure you estimated yourself is `assumed`.
- **quantities** (optional): declare each id, with `scope` when figures could count different things:
  `{"id": "ng_msmes", "scope": {"place": "Nigeria", "year": 2020, "unit": "businesses"}}`. Give each claim the scope its
  source states (`"scope": {"place": "Nigeria", "year": 2017}`). Claims whose scope disagrees are excluded and reported.
  A scope value can be a list of accepted values or `{"min": .., "max": ..}`. Set `"prefer_recent": true` for
  latest-reading figures (prices, rates) so older claims count as stale. `tolerance` (default 0.02) is how close two
  figures must be to count as the same value: use 0 for exact amounts (money on receipts), smaller for rates.
- **checks** (optional): relations you know hold between quantities, with the figure a source gave for the result:
  `{"kind": "sum" | "diff" | "product", "quantities": ["revenue", "cost"], "value": 40, "source_type": "filing"}`.
  `diff` uses the first two quantities. Checks let LIMINAL catch a wrong figure that agrees with nothing.
- **temperature** (optional, 0.25-8): calibration for your own traffic. Fit it once from a few hundred labelled
  examples (`scripts/fit_temperature.py` returns it and a confidence cut-off for a target precision), then send it on
  every request. Above 1 makes confidence less sure; it rarely changes the pick.
  **Without a temperature the request is uncalibrated and a safe default applies:** a value is `trust` only when at
  least 2 independent sources back it (one source alone is always `check`). Sending a fitted temperature uses the
  model as trained (1 source can be enough). `result["calibration"]` says which policy was used.
- **min_independent** (optional, 1-10): how many independent sources must back a value before it can be `trust`.
  Claims sharing a `group` count once; claims without one count once per `source`; stale claims do not count. Set it
  to 2 when one reader or one agent can be confidently wrong (a single model reading a receipt trusted 99.7% of
  receipts with 20 wrong out of 290; requiring 2 removed them). It cannot catch a misreading that several readers
  share: use readers that see different inputs (text, image) and give each input route its own `group`.
- **bounds** (optional): a ceiling or floor from a wider, complete count (census, register):
  `{"quantity": "customers", "max": 13491804, "source": "Lagos population (UNFPA 2022)", "source_type": "official"}`.
  Never use one website's listings or a directory as a bound: it can miss most of the group.

### Read the response

`result["decisions"]`: one per quantity.

```json
{"quantity": "customers", "value": 5000000.0, "trust": "trust" | "check", "confidence": 0.97,
 "reasons": ["only one claim, from a weak source"],
 "candidates": [{"value": 5000000.0, "probability": 0.97, "supported_by": [{"claim": 1, "source": "...", "evidence_id": "..."}]}],
 "excluded": [{"claim": 0, "value": 20000000.0, "reason": "above the ceiling ...", "by": "bound" | "scope"}]}
```

- `trust`: use `value`. Cite the sources in `candidates[0].supported_by`.
- `check`: do not present `value` as settled. Say it needs confirming, give the reasons and the runner-up candidate, or
  look for one more source for that quantity and send the request again.
- `value: null`: nothing usable was in scope. Say so; do not fall back to an excluded claim.
- `excluded`: tell the user which figures were set aside and why (they are often the interesting part).
- `result["record"]`: one verdict for the whole request (a receipt, a form, a report):
  `{"trust": "trust" | "check", "reasons": [...], "fields": 7, "trusted_fields": 7,
  "checks": {"relations": 2, "hold": 2, "fail": 0, "unverifiable": 0}}`. It is `trust` only if every field is `trust`,
  the picked figures satisfy the checks you sent (for each relation, at least one sent check holds), and at least 2
  independent sources back every picked value. Accept the record automatically only on `trust`; otherwise send it to
  a person with the reasons. On 290 test receipts a text reader plus two image readers (group = input route) gave
  0-1 wrong among the 56-58% of receipts accepted, against 5-7 wrong when every field was simply trusted.
- `result["warnings"]`: legal but probably wrong input (a typo'd field, a quantity with no claims, a chain longer than
  tested). Fix the request rather than ignore them.

## 2. liminal/documents

Same endpoint and message format; the content is `{"question": "...", "documents": ["...", "..."], "verify": false}`
(or plain text: `Question: ...` then `Document 1: ...`). Up to 24 documents. Send the raw documents, not your summary of them.
Response (`r.json()["liminal"]`): `answers`, `trust`, `candidates` (`answer`, `probability`, `documents` = 1-based
indexes), `per_document` (what each document said), `usage`. `answers` is a list: it can hold more than one answer, or
`["unknown"]`. Point to the documents behind the chosen answer.

**Without `verify` the label is always `check`.** To be able to get `trust`, set `verify: true`: a language model also
answers the question on its own, and the label is `trust` only when both give the same answers. When they differ, `answers`
holds the language model's answer, the label is `check`, and `note` says so. Use it when you need to act on the answer.

To have the documents read on your own model key, send it in the `X-Upstream-Key` header (OpenRouter by default; other
OpenAI-compatible providers with `X-Upstream-Base` and `X-Upstream-Model`).

## 3. Agent memory (/v1/memory)

Record facts as you work; ask for the current value before acting on one. Never overwrite: record every new
observation and let LIMINAL decide.

### Record: POST /v1/memory/record

```json
{"records": [{"namespace": "<project or user id>", "key": "tests", "value": "failing", "source": "tool", "step": 12,
              "quote": "exit code 1"}]}
```
-> `{"recorded": 1, "ids": [17]}`. A single record without the `records` wrapper also works; up to 500 per call.

- **source** - be strict, this is what the decision rests on:
  - `tool`: shown by a tool's output in this step (exit code, test-runner result, file written, command output).
    Record these from the tool call itself, in code, not from your own reading of it.
  - `user`: the user said it ("we use bun now").
  - `correction`: the user corrected an earlier value ("no, it's staging, not prod").
  - `agent`: your own conclusion or belief that no tool output shows ("the fix should work", "tests pass now" without
    having run them). Record your beliefs honestly as `agent`; never as `tool`.
  - `plan`: what you intend to do. Plans are never the current value.
- **key**: short, stable, snake_case names you reuse: `test_status`, `package_manager`, `db_engine`,
  `deploy_target`, `api_base_url`. The same thing must always get the same key.
- **value**: normalised and short: `passing` / `failing`, `bun`, `/workspace/app`. One value per record.
  Copy paths and identifiers with their exact upper and lower case: `src/App.py` and `src/app.py` are different values.
- **step**: your own step or turn counter, increasing. Send it whenever you can; without it, arrival order is used.
- **namespace**: one per project, repository or user. Memories are separate per API key and namespace.
- **quote**: a few words of evidence (the line of output, the user's words). Under 500 characters.

### Ask: POST /v1/memory/current

`{"namespace": "repo-42", "keys": ["test_status", "package_manager"], "as_of": 40}` (`as_of` optional: the state at an
earlier step). Response:

```json
{"facts": [{"key": "test_status", "value": "failing", "decision": "check",
            "why": "a later record disagrees (agent: passing)", "other_values": ["passing"],
            "supported_by": [{"source": "tool", "step": 12, "quote": "exit code 1"}], "records": 2}]}
```

- `trust`: act on `value` without asking.
- `check`: do not act on it as settled. Re-run the tool that settles it (run the tests, read the file, query the
  config) and record the result as `tool`; or ask the user. `why` says what disagrees.
- `unknown`: nothing usable recorded (`value: null`). Find out, then record it.
- Your own claim alone is never `trust`. If you believe something changed, prove it with a tool and record that.

### Other calls
- `GET /v1/memory/history?namespace=..&key=..`: every record of a key, in order.
- `DELETE /v1/memory?namespace=..&key=..` forgets a key (or the whole namespace without `key`). Only when the user asks
  to forget something or a project is closed.

### Loop pattern

```python
import os, httpx
API, H = os.environ["LIMINAL_URL"], {"Authorization": f"Bearer {os.environ['LIMINAL_API_KEY']}"}
NS = "repo-42"

def record(key, value, source, step, quote=""):
    httpx.post(f"{API}/v1/memory/record", headers=H, timeout=10, json={
        "namespace": NS, "key": key, "value": value, "source": source, "step": step, "quote": quote[:500]}).raise_for_status()

def current(keys, as_of=None):
    r = httpx.post(f"{API}/v1/memory/current", headers=H, timeout=10,
                   json={"namespace": NS, "keys": keys, **({"as_of": as_of} if as_of is not None else {})})
    r.raise_for_status(); return r.json()

def run_tool(cmd):
    out = shell(cmd)                                    # your tool
    record("last_exit_code", str(out.exit_code), "tool", step, quote=out.tail[-200:])
    if is_test_command(cmd):
        record("test_status", "passing" if out.exit_code == 0 else "failing", "tool", step, quote=out.tail[-200:])
    return out

facts = current(["test_status"])["facts"][0]
if facts["decision"] != "trust" or facts["value"] != "passing":
    run_tool("pytest -q")                               # settle it before claiming success
```

## Errors

All errors: `{"error": {"message": "...", "type": "...", "code": <status>}}`. The `x-request-id` response header
identifies the call; include it when reporting a problem.

| code | do |
|---|---|
| 400 / 422 | your request is wrong; the message names the field. Fix it; do not retry unchanged |
| 401 | bad key: stop and tell the user |
| 402 | out of credit: stop and tell the user. For memory, nothing was recorded or answered: treat the fact as `unknown` |
| 404 | unknown model: use `liminal/decide`, `liminal/decide-many`, `liminal/decide-1`, `liminal/decide-2` or `liminal/documents` |
| 409 | `memory_full`: this key's memory is at its cap and nothing was stored. Tell the user; forget records only if they agree |
| 413 | body too large: split the claims or documents across calls |
| 429 | rate limit: wait (honour `Retry-After` if present), then retry |
| 500 | engine error: retry once; then report with the request id |
| 503 | the database is briefly unreachable: wait `Retry-After` seconds, then retry. A memory record may already be stored |
| 502 | upstream LLM failed (documents only): retry once after a few seconds |

Price (USD, prepaid): every decide model $0.10 per 1,000 calls; documents $0.10 per 1,000 documents read ($0.03 with your
own model key), plus $0.50 per 1,000 calls with `verify` ($0.03 with your own key); memory $0.01 per 1,000 records and
$0.05 per 1,000 facts asked for. Limits per key: 180 requests a minute for decide and for memory, 60 for documents.

Health: `GET /health` (alive), `GET /ready` (models verified). `GET /v1/usage` shows remaining credit on prepaid keys.

## Rules

- Send every figure you found, each with its real source and source type; let LIMINAL weigh them.
- Never present a `check` answer as fact, never act on a `check` memory fact without settling it first.
- Never upgrade your own belief to `tool` or `user` to get a `trust`.
- Keep keys and quantity ids stable across calls.
- Report `excluded` claims and `why` texts to the user in plain words; they explain the decision.
