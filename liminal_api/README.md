# LIMINAL API

An OpenAI-compatible model provider. Any OpenAI client, or a gateway such as Cencori or OpenRouter, calls it with a
base URL and a model name. Nothing in it is specific to one customer.

## Skill for AI agents

`liminal_api/skill/liminal/SKILL.md` tells an AI agent (Claude, Codex, Cursor and others that read Agent Skills) how
to build every LIMINAL request and act on every response: which endpoint, how to fill claims / scope / checks /
bounds, how to record memory with honest sources, what to do on `trust` / `check` / `unknown`, and each error code.
Any running server also serves it at `GET /skill.md` (no key needed):

```bash
curl -s $URL/skill.md -o .claude/skills/liminal/SKILL.md     # Claude Code; other agents: their skills folder
```

## Models (POST /v1/chat/completions)

| model | send (last user message) | get back |
|---|---|---|
| `liminal/decide` | JSON: `quantities` (optional), `claims` (quantity, value, source, source_type or reliability, evidence_id, as_of), `checks` (optional sums/differences) | the value to believe per quantity, confidence, `trust`/`check`, every candidate with the claims behind it |
| `liminal/decide-2` | same as `liminal/decide` | same as `liminal/decide`, plus long chains of linked checks (see below) |
| `liminal/documents` | JSON `{"question", "documents": [...], "verify": false}` or plain text `Question: ...` then `Document 1: ...` | the answer(s), `trust`/`check`, candidates with the documents behind them, what each document said |

Results are in `choices[0].message.content`, and the full structured result in the top-level `liminal` field.
`stream: true` is supported (one content chunk, then `[DONE]`). `GET /v1/models` lists the models; `GET /health`.
Every decide result names the `model` that answered and, per quantity, the reasoning `steps` it used.

### Scope: make sure every claim counts the same thing

Give a quantity a `scope` (what it must count) and each claim the `scope` its source states. Claims whose scope
disagrees are excluded before LIMINAL weighs anything, and listed per decision under `excluded` with the reason.

```json
{"quantities": [{"id": "ng_msmes", "scope": {"place": "Nigeria", "survey": 2020}}],
 "claims": [{"quantity": "ng_msmes", "value": 39654385, "source": "guardian.ng (SMEDAN/NBS report)", "source_type": "news",
             "scope": {"place": "Nigeria", "survey": 2020}},
            {"quantity": "ng_msmes", "value": 41500000, "source": "smedan.gov.ng (2017 survey)", "source_type": "official",
             "scope": {"survey": 2017}}]}
```

- **Keys** are free: place, year, survey, unit, counts, base_year, and so on. Matching is case-insensitive.
- **Lists and ranges:** a list accepts any of its values, and `{"min": .., "max": ..}` gives a numeric range.
- **Wording:** a text value passes if every word the quantity asks for appears in the claim's value (`"micro
  enterprises"` matches `"registered micro enterprises"`). Every script is compared, with tone marks and currency
  signs; text typed without its tone marks (`Abeokuta` for `Abẹ́òkúta`) does not match, so list both spellings.
- **Unstated keys:** a claim that doesn't state a key passes, unless the quantity sets `"scope_strict": true`.
- **Nothing in scope:** if no claim matches, the decision comes back with `value: null` and `check`.
- **No scope, no change:** requests without `scope` behave exactly as before.

Get the scope from your extractor: ask it what each figure counts, as well as its value (developer notes, section 8).
On 13 real Nigerian figures, adding scope where the source names stated it took both decide models from 22 to 25 of
26 right, with zero trust errors.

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

### Bounds: what a quantity cannot exceed or fall below

A count of a wider group is a ceiling for a narrower one: all Lagos residents (13.49m) for "working adults on the
Lagos mainland". Send it as a bound, not as a rival claim:

```json
"bounds": [{"quantity": "customers", "max": 13491804, "source": "Lagos population (UNFPA 2022)", "source_type": "official"}]
```

- Bounds are applied by code, not by the model (LIMINAL was trained on equalities). A claim outside a bound (beyond its
  `tolerance`, default 2%) is excluded when the bound's source is at least as reliable as the claim; excluded claims come
  back under `excluded` with `"by": "bound"`.
- A weaker bound never removes a stronger claim: it adds `bound_warnings` and makes the decision `check`.
- If every claim breaks a bound, `value` is null and `trust` is `check`.
- Only send a bound you know is complete: a census or register is a ceiling; one website's listings or a directory is
  not (it can miss most of the group), and is not a safe floor either (listings are not active units).

## Agent memory (`/v1/memory/*`)

Record-as-you-go memory for agents. Record facts as the agent works; ask for the current value when it needs one.
LIMINAL decides from every record of the key and says `trust` (act on it), `check` (confirm first) or `unknown`.

| source | meaning | how to record it |
|---|---|---|
| `tool` | shown by a tool's output (exit code, test-runner result, file written, cwd) | code hook on the tool call - exact, free |
| `user` | stated by the user | from the user's message |
| `correction` | an explicit correction of an earlier value | from the user's message |
| `agent` | the agent's own belief or conclusion | small LLM recorder, or the agent's own call |
| `plan` | intended, not done - never the current value | same |

```bash
curl -s $URL/v1/memory/record -H "Authorization: Bearer $KEY" -d '{"records": [
  {"namespace": "repo-42", "key": "tests", "value": "failing", "source": "tool", "step": 5, "quote": "exit code 1"},
  {"namespace": "repo-42", "key": "tests", "value": "passing", "source": "agent", "step": 6, "quote": "the tests pass now"}]}'
curl -s $URL/v1/memory/current -H "Authorization: Bearer $KEY" -d '{"namespace": "repo-42", "keys": ["tests"]}'
# -> {"facts": [{"key": "tests", "value": "failing", "decision": "check",
#      "why": "a later record disagrees (agent: passing)", "other_values": ["passing"], ...}]}
```

- `step` is the agent's own clock (step or turn number); without it, arrival order is used. `as_of` asks for the state
  at an earlier step. `GET /v1/memory/history?namespace=&key=` lists the records; `DELETE /v1/memory?namespace=&key=`
  forgets a key (or the whole namespace without `key`).
- `trust` needs a `tool`, `user` or `correction` record behind the chosen value: the agent's word alone is `check`.
- Letter case is ignored only for plain words (`Main` = `main`). In paths, identifiers and mixed-case names
  (`src/App.py`) a difference in case is a different value. The value comes back spelled as the newest `tool`, `user` or
  `correction` record has it. Composed and combining Unicode forms are the same text, in keys and namespaces too.
- Memories are separate per API key and namespace. Store: Postgres when `DATABASE_URL` is set, else SQLite at `LIMINAL_MEMORY_DB` (default
  `liminal_api/memory.db`; put it on a persistent volume in Docker).
- Measured (SUMMARY BC/BD): 36 real SWE-bench agent runs, tool facts by hooks, beliefs by a one-step LLM recorder, a
  false "tests pass now" inserted after half the failing runs: 633 questions, accuracy 1.000, 559 `trust` with 0 wrong;
  right after a false claim 74/74 correct (latest-record-wins: 6/74), 66 of them `check`. `current` p50 18 ms, p95 30 ms
  (in-process). Caveats: one agent type (OpenHands, coding), the false claims were inserted, and the hook facts are
  exact by construction - the test is that a belief never overrides a tool fact. A belief that is right and newer than
  any tool fact (the user fixed it outside the agent's view) stays `check`, by design.
- No LLM call at query time.

### Limits and prices

They apply to prepaid keys. Keys in `LIMINAL_API_KEYS`, and a server run without keys, have no cap and pay nothing.

| setting | default | starting value from | meaning |
|---|---|---|---|
| `memory-cap` | 100000 | `LIMINAL_MEMORY_CAP` | records one key may hold; `off` = no cap |
| `memory-billing` | on | `LIMINAL_MEMORY_BILLING` | `off` = memory is free |
| `memory-record-price` | 0.01 | `LIMINAL_PRICE_MEMORY_RECORD_PER_1K` | USD per 1,000 records stored |
| `memory-current-price` | 0.05 | `LIMINAL_PRICE_MEMORY_CURRENT_PER_1K` | USD per 1,000 facts asked for (each entry of `keys`) |

An admin changes them on the running server, on the admin page or with the commands below, for every key or for one; the next request uses the new value. A key's own
value wins over the server's, and the server's over the environment's.

```bash
python -m liminal_api.admin settings --name acme               # current values, and where each comes from
python -m liminal_api.admin set memory-cap 50000 --name acme   # one key
python -m liminal_api.admin set memory-cap off                 # every key without its own value
python -m liminal_api.admin set memory-billing off --name acme
python -m liminal_api.admin reset memory-cap --name acme       # back to the server's value
```

- Over the cap, `record` answers 409 `memory_full` and stores nothing from the request. Lowering the cap deletes nothing.
- Without enough credit, `record` and `current` answer 402 and do nothing. `history` and `DELETE` are always free.
- `GET /v1/usage` shows a prepaid key its record count, cap and prices.
- All memory endpoints share one rate limit per key: `LIMINAL_RPM_MEMORY` (default 180 a minute, 0 = off).

## Errors and warnings

| status | when | what to do |
|---|---|---|
| 400 | body is not a JSON object; `messages` missing or empty; the last user message is not a JSON object | fix the envelope |
| 401 | missing or wrong API key | |
| 402 | prepaid balance cannot cover the call (nothing was spent) | press Request credit on the dashboard; an admin sees it on `/admin` and tops up |
| 404 | unknown model, or `liminal/decide-2` not installed | |
| 409 | `memory_full`: the key is at its record cap; nothing was stored | forget old records, or ask the operator |
| 413 | body over `LIMINAL_MAX_BODY_BYTES` (default 4 MB) | split the request |
| 422 | the request breaks the schema: NaN or infinite numbers, numbers above 1e18, repeated quantity ids, a bound with min above max or no side, no claims, `"1,200"` as a number | the message names the field |
| 429 | rate limit; see `Retry-After` | |
| 503 | the database is not reachable | retry after `Retry-After` seconds |
| 500 | a bug in the engine; the message carries the request id (also in the `x-request-id` header) | report the id |
| 502 | `liminal/documents` only: the upstream reader model failed or timed out | retry |

A request that is legal but probably a mistake is decided and comes back with `warnings`, for example:
claims for a quantity not listed in `quantities`; a declared quantity with no claims (its decision has `value: null`);
a check or bound naming a quantity with no claims; a `diff` of more than two quantities; unknown field names (a typo
such as `soruce_type` would otherwise silently fall back to the default reliability); a chain of cross-checks longer
than the model is tested on (8 links for `liminal/decide`, 32 for `liminal/decide-2`).

## Running in production

- `GET /health` is liveness; `GET /ready` returns 503 unless the decide model file is verified, and reports
  `decide-2`, whether `liminal/documents` has an upstream key, and whether billing is on.
- At start every file in `models/api/` must match the sha256 in `models/api/manifest.json`, or the server refuses to
  start (a wrong or damaged copy is caught; `LIMINAL_SKIP_INTEGRITY=1` only for local experiments).
- One JSON log line per request on stdout: time, request id, path, status, ms, model and an 8-character hash of the
  key. Never the payload or the key. Send `x-request-id` to use your own id; every reply carries it.
- The model runs off the event loop, so `/health` answers during long requests. One process served about 31 typical
  decide requests a second (p95 280 ms at 8 concurrent clients, 4-core laptop VM, `LIMINAL_THREADS=2`); more engine
  copies in one process were slower (Python's GIL), so scale with processes or replicas, and set rate limits at the
  gateway (limits here are per process).
- Settings: `LIMINAL_THREADS` (2), `LIMINAL_ENGINE_COPIES` (1), `LIMINAL_MAX_BODY_BYTES` (4194304),
  `LIMINAL_UPSTREAM_TIMEOUT` seconds (120), `LIMINAL_LOG_LEVEL` (INFO).
- `scripts/edge_sweep.py` and `scripts/load_test.py` re-run the edge-case sweep and the load test.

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

## Database

Set `DATABASE_URL` (`postgres://...` or `postgresql://...`, `sslmode` and other options in the URL are honoured) and
everything is stored in that Postgres database: keys, balances, usage, accounts, settings and agent memory. The tables are
created at the first start. Without it, LIMINAL uses two SQLite files (`LIMINAL_DB`, `LIMINAL_MEMORY_DB`), which is meant
for local use. The server logs which one it uses, never the URL, and refuses to start if the URL is wrong or unreachable.

- `LIMINAL_DB_POOL` (default 5) is the most connections one server process opens. Managed plans allow few.
- A dropped connection is replaced. While the database is down, calls get 503 and `/ready` says `"database": "unreachable"`.
- Pick a database in the same region as the server: a charged call makes several short queries.
- Bring over memory recorded in SQLite before the new server takes traffic. It can be repeated without making duplicates,
  and the file is only read. Memory belongs to the API key that recorded it, so records made on a server without keys stay
  out of reach of any real key:

```bash
python -m liminal_api.admin copy-memory --source liminal_api/memory.db --dry-run
python -m liminal_api.admin copy-memory --source liminal_api/memory.db
```

Tests run on SQLite, and on Postgres when `LIMINAL_TEST_DATABASE_URL` is set (`tests/conftest.py` shows how).

## Admin page

`/admin` in the web app: an overview (requests, charges, upstream cost, customers low on credit, a globe that filters by country), quality checks, memory settings for the server or one key, keys (create, top up, disable, enable), accounts
(create, top up) and a log of every change with who made it and the old and new value. Changes made with the command line
are logged too, as `command line`.

`LIMINAL_ADMIN_EMAIL` (comma-separated) decides who may use it, checked on every request; for everyone else the page and its
`/v1/admin/*` endpoints answer 404. `LIMINAL_ADMIN_PASSWORD` is a temporary password, used only to create an admin account
that does not exist yet; it must be replaced at the first sign-in. Nobody can sign up with an admin's email.

### Countries

Every customer can have a country: chosen at sign-up, or set by an admin (Overview, Accounts, Keys). Separately, each charged call
can be stored with the country it came from, as a two-letter code; the address is never stored. That needs one of these:

- Behind Cloudflare: `LIMINAL_COUNTRY_HEADER=CF-IPCountry`. Only when every request passes through it, or callers can forge it.
- An IP-to-country list at `data/dbip-country-lite.csv.gz` (or `LIMINAL_GEOIP_FILE`), read at the next start. The free monthly list
  from <https://db-ip.com/db/download/ip-to-country-lite> (CSV) fits. It is not in the repo. Its license (CC BY 4.0) asks for the link to
  DB-IP that the admin page shows. With Docker: `docker compose -f deploy/docker-compose.yml cp FILE liminal:/app/data/dbip-country-lite.csv.gz`, then restart.

Say in your privacy policy that you store the country of each request.

### Quality checks

The Quality tab asks the served models fixed questions with known answers (`liminal_api/quality.py`, `quality_set.json.gz`) and saves
each result with the model file's version. Watch the wrong answers among those marked `trust`. `decide` and `memory` run here in
seconds and cost nothing; `documents` (10 questions) calls the upstream LLM on your key. The figures and memory questions were used
while LIMINAL was developed, so they show that something broke, not how accurate a customer's answers are. The tab also shows how
customers' charged answers were marked per day, counted from this version on.

## Rate limits

Per API key, a token bucket: `LIMINAL_RPM_DECIDE` (default 180 requests a minute, shared by `decide` and `decide-2`),
`LIMINAL_RPM_DOCUMENTS` (default 60) and `LIMINAL_RPM_MEMORY` (default 180, shared by the memory endpoints); 0 turns a limit off. Every response carries `x-ratelimit-limit-requests`,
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
pip install -r requirements.txt torch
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
