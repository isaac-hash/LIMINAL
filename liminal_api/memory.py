"""liminal/memory: record-as-you-go agent memory.

An agent (or its tool-call hooks) records facts as it works; when it needs a fact, LIMINAL decides the current value
from every record of it and labels it `trust` (act on it) or `check` (confirm first).

Sources, most to least reliable by default:
  tool        - shown by a tool's output (record these with code hooks on tool calls: exact and free)
  user        - stated by the user
  correction  - a stated correction of an earlier value
  agent       - the agent's own belief or conclusion, not shown by a tool
  plan        - something intended, not done: never the current value
Decision (tested on 36 real SWE-bench runs, SUMMARY BC/BD): LIMINAL over the records with reliabilities from a table
measured on past memories; plans excluded; `trust` needs a tool / user / correction record behind the chosen value -
the agent's word alone is at most `check`. When an agent's claim contradicts a later-or-earlier tool fact it stays `check`.
Store: Postgres when DATABASE_URL is set, else SQLite (LIMINAL_MEMORY_DB, default memory.db next to the API). One memory
per API key and namespace.
"""
from __future__ import annotations

import json, os, threading, time, unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from liminal_api import db as DBL
from liminal_api import decide as D
from liminal_api.billing import memory_owner

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models" / "api"
KIND = {"tool": "update", "user": "update", "correction": "correction", "agent": "inferred", "plan": "plan"}
FIRM_SHOWN = {"update", "correction", "fell_through"}
ASSERTIVE = FIRM_SHOWN | {"passing"}
BACKED = {"tool", "user", "correction"}
MAX_RECORDS_PER_KEY = 400            # older records beyond this are summarised away (newest kept)


class Record(BaseModel):
    namespace: str = Field("default", min_length=1, max_length=200)
    key: str = Field(..., min_length=1, max_length=200)
    value: str = Field(..., min_length=1, max_length=2000)
    source: Literal["tool", "user", "correction", "agent", "plan"]
    step: float | None = Field(None, allow_inf_nan=False)   # the agent's own clock (step number, turn); default: arrival order
    quote: str = Field("", max_length=500)

    @field_validator("namespace", "key", "value", "quote")
    @classmethod
    def storable(cls, v: str) -> str:
        if "\0" in v:
            raise ValueError("must not contain NUL characters")      # Postgres text cannot hold them
        return v


class RecordBatch(BaseModel):
    records: list[Record] = Field(..., min_length=1, max_length=500)


class CurrentQuery(BaseModel):
    namespace: str = Field("default", min_length=1, max_length=200)
    keys: list[Annotated[str, Field(max_length=200)]] = Field(..., min_length=1, max_length=100)
    as_of: float | None = None       # only records at or before this step


class Table:
    """Reliability of a record's value being current, by (phrasing, superseded, age, later contradicted)."""

    def __init__(self, path: Path):
        d = json.loads(path.read_text())
        self.prior = tuple(d["prior"]); self.n, self.hits = defaultdict(float), defaultdict(float)
        for r in d["rows"]:
            f = tuple(r["f"]); self.n[f] = r["n"]; self.hits[f] = r["hits"]

    def __call__(self, f):
        a, b = self.prior
        if self.n.get(f):
            r = (self.hits[f] + a) / (self.n[f] + a + b)
        else:
            hs = sum(self.hits[g] for g in self.n if g[:2] == f[:2] and g[3:] == f[3:])
            ns = sum(self.n[g] for g in self.n if g[:2] == f[:2] and g[3:] == f[3:])
            r = (hs + a) / (ns + a + b)
        return min(max(r, 0.05), 0.95)


def _age(i, n):
    age = n - 1 - i
    return "recent" if age < 5 else ("mid" if age < 15 else "old")


def _features(vis, n):
    out = []
    for v in vis:
        sup = any(w["t"] > v["t"] and w["shown"] in FIRM_SHOWN and w["value"] != v["value"] for w in vis)
        later = any(w["t"] > v["t"] and w["shown"] in ASSERTIVE and w["value"] != v["value"] for w in vis)
        out.append((v["shown"], sup, _age(v["t"], n), later))
    return out


def _nfc(s: str) -> str:
    """One Unicode form, so the same text typed as composed or combining characters is the same text."""
    return unicodedata.normalize("NFC", s)


def _plain(v: str) -> bool:
    """Ordinary words (main, Passing, NOT FOUND), where case carries no meaning. Paths, identifiers, versions and
    mixed-case names (src/App.py, MAX_SIZE, MyClass) are not: there a difference in case is a different value."""
    letters = "".join(ch for ch in v if unicodedata.category(ch)[0] != "M" and ch not in "-'")
    return all(w.isalpha() and w in (w.lower(), w.upper(), w.capitalize()) for w in letters.split())


def _norm(v: str) -> str:
    v = " ".join(_nfc(str(v)).split()).strip().strip("'\"`").rstrip("/")
    return _nfc(v.lower()) if _plain(v) else v


def _setup(c: DBL.Conn) -> None:
    c.create("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, ns TEXT, "
             "key TEXT, value TEXT, source TEXT, step REAL, quote TEXT, ts REAL)")
    c.create("CREATE INDEX IF NOT EXISTS rk ON records (owner, ns, key, id)")
    if c.pg:      # which SQLite record a row was copied from (liminal_api/copy_memory.py); empty for all others
        c.create("ALTER TABLE records ADD COLUMN IF NOT EXISTS origin TEXT")
        c.create("CREATE UNIQUE INDEX IF NOT EXISTS records_origin ON records (origin)")


class MemoryFull(Exception):
    """The batch would take the owner past its record cap. Nothing from it was stored."""


class Memory:
    def __init__(self, db: str | None = None):
        """`db`: a SQLite file to use instead of LIMINAL_MEMORY_DB (ignored when DATABASE_URL is set)."""
        self.store = DBL.Store(lambda: db or os.environ.get("LIMINAL_MEMORY_DB") or HERE / "memory.db", _setup)
        self.table = Table(MODELS / "memory_table.json")
        self.engine = D.Engine(MODELS / "memory_liminal.pt", slots=160, quantities=48, max_factors=400,
                               steps=(12, 3, 160), fit_batch=True)
        self.engine.temperature = 1.0      # memory's labels are tuned on the model as trained (not the uncalibrated default)
        self.elock = threading.Lock()

    @staticmethod
    def owner(api_key: str) -> str:
        return memory_owner(api_key)

    def count(self, owner: str) -> int:
        with self.store.read() as c:
            return c.execute("SELECT COUNT(*) FROM records WHERE owner=?", (owner,)).fetchone()[0]

    def counts(self, owners: list[str]) -> dict[str, int]:
        if not owners:
            return {}
        with self.store.read() as c:
            return dict(c.execute(f"SELECT owner, COUNT(*) FROM records WHERE owner IN ({','.join('?' * len(owners))}) "
                                  "GROUP BY owner", owners).fetchall())

    def record(self, owner: str, batch: RecordBatch, cap: int | None = None) -> list[int]:
        """Store the whole batch, or none of it (MemoryFull) when the owner would hold more than `cap` records."""
        now = time.time()
        rows = [(owner, _nfc(r.namespace), _nfc(r.key), r.value, r.source, r.step, r.quote, now) for r in batch.records]
        with self.store.write() as c:
            c.lock("memory|" + owner)            # one batch at a time per owner: keeps the cap exact and ids in arrival order
            if cap is not None:
                n = c.execute("SELECT COUNT(*) FROM records WHERE owner=?", (owner,)).fetchone()[0]
                if n + len(rows) > cap:
                    raise MemoryFull(f"memory is full: this key holds {n} of {cap} records and the request adds "
                                     f"{len(rows)}; nothing was stored")
            got = c.execute("INSERT INTO records (owner, ns, key, value, source, step, quote, ts) VALUES " +
                            ",".join(["(?,?,?,?,?,?,?,?)"] * len(rows)) + " RETURNING id", [x for r in rows for x in r]).fetchall()
        return sorted(i for i, in got)

    def history(self, owner, ns, key, as_of=None):
        with self.store.read() as c:
            rows = c.execute("SELECT id, value, source, step, quote FROM records WHERE owner=? AND ns=? AND key=? "
                             "ORDER BY id DESC LIMIT ?", (owner, _nfc(ns), _nfc(key), MAX_RECORDS_PER_KEY)).fetchall()
        rows = [dict(zip(("id", "value", "source", "step", "quote"), r)) for r in reversed(rows)]
        if as_of is not None:
            rows = [r for r in rows if r["step"] is None or r["step"] <= as_of]
        # order: by the agent's step when given, else arrival; ties keep arrival order
        if rows and all(r["step"] is not None for r in rows):   # the agent's clock when every record has one
            rows.sort(key=lambda r: (r["step"], r["id"]))
        return rows

    def browse(self, owner, limit=50, offset=0) -> list[dict]:
        """The facts one owner has recorded, most recently written first (for the web app's history page)."""
        with self.store.read() as c:
            rows = c.execute("SELECT ns, key, COUNT(*), MAX(ts) FROM records WHERE owner=? GROUP BY ns, key "
                             "ORDER BY MAX(id) DESC LIMIT ? OFFSET ?", (owner, limit, offset)).fetchall()
        return [dict(zip(("namespace", "key", "records", "last_recorded"), r)) for r in rows]

    def forget(self, owner, ns, key=None) -> int:
        with self.store.write() as c:
            q, a = ("DELETE FROM records WHERE owner=? AND ns=?", [owner, _nfc(ns)])
            if key:
                q += " AND key=?"; a.append(_nfc(key))
            n = c.execute(q, a).rowcount
        return n

    def current(self, owner, ns, key, as_of=None) -> dict:
        return self.resolve(key, self.history(owner, ns, key, as_of))

    def resolve(self, key: str, rows: list[dict]) -> dict:
        """The current value of one fact, from its records in order."""
        firm = [r for r in rows if r["source"] != "plan"]
        base = {"key": key, "records": len(rows)}
        if not firm:
            return {**base, "value": None, "decision": "unknown",
                    "why": "no records" if not rows else "only plans recorded - nothing done yet"}
        # each distinct (value, source) counted once, newest kept (echoes do not add weight)
        vis, seen = [], set()
        for i, r in reversed(list(enumerate(firm))):
            k_ = (_norm(r["value"]), r["source"])
            if k_ not in seen:
                seen.add(k_); vis.append({"t": i, "value": _norm(r["value"]), "shown": KIND[r["source"]], "rec": r})
        vis.reverse()
        codes, claims, orig = {}, [], {}
        for v, f in zip(vis, _features(vis, len(firm))):
            codes.setdefault(v["value"], float(len(codes) + 1)); orig[codes[v["value"]]] = v["rec"]["value"]
            claims.append({"quantity": "x", "value": codes[v["value"]], "reliability": self.table(f),
                           "source": f"{v['rec']['source']} #{v['rec']['id']}"})
        with self.elock:
            d = self.engine.decide(D.DecideRequest(claims=claims))["decisions"][0]
        val = orig.get(d["value"])
        chosen = [r for r in firm if _norm(r["value"]) == _norm(val or "")]
        backed = any(r["source"] in BACKED for r in chosen)
        if chosen:                       # spelled as the newest tool / user / correction record has it, not the agent
            val = ([r for r in chosen if r["source"] in BACKED] or chosen)[-1]["value"]
        others = sorted({r["value"] for r in firm if _norm(r["value"]) != _norm(val or "")})
        last_chosen = max((i for i, r in enumerate(firm) if _norm(r["value"]) == _norm(val or "")), default=-1)
        contra = [r for i, r in enumerate(firm) if i > last_chosen and _norm(r["value"]) != _norm(val or "")]
        decision = "trust" if d["trust"] == "trust" and backed else "check"
        why = ("backed by " + " and ".join(sorted({r["source"] for r in chosen if r["source"] in BACKED})) if decision == "trust" else
               "only the agent's own word supports it" if not backed else
               "a later record disagrees (" + ", ".join(f"{r['source']}: {r['value']}" for r in contra[-2:]) + ")" if contra
               else "the records disagree")
        return {**base, "value": val, "decision": decision, "why": why, "other_values": others[:10],
                "supported_by": [{"source": r["source"], "step": r["step"], "quote": r["quote"]} for r in chosen[-3:]]}
