"""Quality checks for the admin page: fixed questions with known answers, run against the engines this server serves.

The number that matters is trusted_wrong: how often an answer was labelled `trust` and was wrong. Every run is saved with the
version of the model file it ran on. Customers' calls have no known answers, so for them only the share of `trust` and `check`
is counted (billing.trust_by_day). The questions are in quality_set.json.gz:
  decide     13 Nigerian figures as web sources state them, asked with and without a preference for recent ones (SUMMARY AL)
  memory     633 questions over 36 real coding-agent runs, with false "tests pass now" claims added (SUMMARY BD)
  documents  10 short made-up questions; needs the upstream LLM, so it costs money
The first two were used while LIMINAL was developed: they show that a change broke something, not how accurate a customer's
answers are.
"""
from __future__ import annotations

import gzip, json, threading, time
from functools import lru_cache
from pathlib import Path

from liminal_api import billing as B
from liminal_api import decide as D
from liminal_api import documents as DOC
from liminal_api import memory as MEM

HERE = Path(__file__).resolve().parent
SUITES = {"decide": "decide", "decide-1": "decide", "decide-2": "decide", "decide-many": "decide", "memory": "memory", "documents": "documents"}     # model -> its questions
MAX_MISSES = 20
_running = threading.Lock()


class Busy(Exception):
    pass


@lru_cache(1)
def questions() -> dict:
    return json.loads(gzip.decompress((HERE / "quality_set.json.gz").read_bytes()))


def _count(suite: str) -> int:
    q = questions()[SUITES[suite]]
    return sum(len(run["questions"]) for run in q) if suite == "memory" else len(q)


@lru_cache(1)
def _manifest() -> dict:
    return json.loads((MEM.MODELS / "manifest.json").read_text())


def version(suite: str) -> str:
    """Identifies the model file."""
    return (_manifest().get(suite) or {}).get("sha256", "")[:12]


class _Replay(MEM.Memory):
    """The memory decision over records held here, so a check never touches the memory store."""

    def __init__(self, real: MEM.Memory):
        self.table, self.engine, self.elock, self.rows = real.table, real.engine, real.elock, []

    def history(self, owner, ns, key, as_of=None):
        rows = [r for r in self.rows if r["key"] == key and r["step"] <= as_of]
        return rows[-MEM.MAX_RECORDS_PER_KEY:]


# Each yields (question, expected, got, trusted, right, upstream cost).
def _decide(pool):
    for q in questions()["decide"]:
        d = pool.run(D.DecideRequest(**q["request"]))["decisions"][0]
        lo, hi = q["accept"]
        right = d["value"] is not None and lo - 1e-9 <= d["value"] <= hi + 1e-9
        yield q["question"], f"{lo:,} to {hi:,} {q['unit']}", "nothing" if d["value"] is None else f"{d['value']:,}", d["trust"] == "trust", right, 0.0


def _memory(real):
    m = _Replay(real)
    for run in questions()["memory"]:
        m.rows = [{"id": i, "key": k, "value": v, "source": s, "step": t, "quote": ""} for i, (k, v, s, t) in enumerate(run["records"])]
        for key, step, want in run["questions"]:
            f = m.current("", "", key, step)
            yield f"{key.replace('_', ' ')} at step {step}", want, f["value"] or "nothing", f["decision"] == "trust", f["value"] == want, 0.0


def _documents(engine):
    for q in questions()["documents"]:
        r = engine.answer(DOC.DocumentsRequest(question=q["question"], documents=q["documents"], verify=True))
        got, want = r["answers"], q["answers"]
        right = len(got) == len(want) and all(any(DOC.match(g, w) for g in got) for w in want)
        yield q["question"], "; ".join(want), "; ".join(got), r["trust"] == "trust", right, r["usage"]["cost"]


def run(suite: str, engine, who: str) -> dict:
    """Ask every question of a suite, save the result and return it. One run at a time."""
    if not _running.acquire(blocking=False):
        raise Busy("a check is already running; wait for it to finish")
    try:
        t0, n, correct, trusted, wrong, cost, misses = time.time(), 0, 0, 0, 0, 0.0, []
        for question, want, got, trust, right, usd in {"decide": _decide, "memory": _memory, "documents": _documents}[SUITES[suite]](engine):
            n += 1; correct += right; trusted += trust; wrong += trust and not right; cost += usd
            if not right:
                misses.append({"question": question, "expected": want, "got": got, "trusted": trust})
        misses.sort(key=lambda x: not x["trusted"])
        row = (time.time(), who, suite, version(suite), n, correct, trusted, wrong, time.time() - t0, cost, json.dumps(misses[:MAX_MISSES]))
        with B.DB.write() as c:
            c.execute("INSERT INTO evals (ts, who, suite, version, total, correct, trusted, trusted_wrong, seconds, cost_usd, misses) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?)", row)
        return _shown(row)
    finally:
        _running.release()


def _shown(r) -> dict:
    out = dict(zip(("ts", "who", "suite", "version", "total", "correct", "trusted", "trusted_wrong", "seconds", "cost_usd", "misses"), r))
    return {**out, "seconds": round(out["seconds"], 1), "cost_usd": round(out["cost_usd"], 6), "misses": json.loads(out["misses"])}


def results(suites, runs: int = 10) -> list[dict]:
    """Per suite: its size, the model's version now, and the newest runs first."""
    out = []
    with B.DB.read() as c:
        for s in suites:
            rows = c.execute("SELECT ts, who, suite, version, total, correct, trusted, trusted_wrong, seconds, cost_usd, misses FROM evals "
                             "WHERE suite = ? ORDER BY id DESC LIMIT ?", (s, runs)).fetchall()
            out.append({"suite": s, "questions": _count(s), "version": version(s), "runs": [_shown(r) for r in rows]})
    return out
