# Agent-memory demo: standard memory updates, with LIMINAL as an add-on

An assistant hears facts about its user over many chats ("I've moved to Leeds", "I'm thinking of moving to Bristol",
"my mum still says I live in York"). When it needs a fact, which one is current?

- **Standard** (`memory/standard.py`): the newest fact replaces the old one (latest wins), or only firm statements
  replace it (latest firm wins).
- **LIMINAL add-on** (`memory/liminal_layer.py`): keep every mention; when a fact is needed, send all mentions as
  claims, with reliabilities measured from past chats (phrasing, whether a later firm statement contradicts it, age).
  Mentions of a total ("my three pets") become sum checks on the parts. LIMINAL returns the value plus `trust`
  (use it) or `check` (ask the user).

## Run

```
pip install torch pydantic numpy
python demos/agent_memory/eval/synthetic.py
```

No LLM calls; the engine in this repo (`liminal_api/decide.py`, `models/api/decide_liminal.pt`) is used directly.

Results so far: `eval/RESULTS.md`.

`.cache/lim.tgz` is a bundle of the engine code used to run the study in a cloud workspace; it can be deleted.
