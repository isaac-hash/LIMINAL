"""CONFLICTS pilot (SUMMARY BU): 20 questions from Google's rag_conflicts (arXiv 2506.08500, Apache 2.0) through
liminal/documents, to see what the data ships and how answers can be graded before the full run (from 15 Jan 2027).

Data: DATA/CONFLICTS/conflicts.jsonl (458 questions, ~9 search results each, conflict_type, correct_answer; the answer
is empty for most 'opinions' and 'complementary' questions). Each search result becomes one document: title, date,
then the 512-token window (the snippet when the window is empty). Stratified sample, seed 0:
6 no conflict, 6 outdated, 2 misinformation, 3 opinions, 3 complementary.
Per question: liminal/documents with verify=true (LIMINAL's answer + the LLM-alone answer over all documents).
Grading: an LLM judge (same upstream model) says whether an answer states the gold answer, where one exists;
and the trust label against the conflict type ('trust' is right for no-conflict questions, 'check' for the rest).
Every upstream call is cached in results/conflicts_pilot/cache/.  -> results/conflicts_pilot/result.json"""
import hashlib, json, random, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from liminal_api import documents as DOC

DATA = ROOT / "DATA" / "CONFLICTS" / "conflicts.jsonl"
OUT = ROOT / "results" / "conflicts_pilot"; CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
PLAN = {"No conflict": 6, "Conflict due to outdated information": 6, "Conflict due to misinformation": 2,
        "Conflicting opinions and research outcomes": 3, "Complementary information": 3}


def sample():
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    rng = random.Random(0); out = []
    for ct, n in PLAN.items():
        pool = [r for r in rows if r["conflict_type"] == ct]
        pool.sort(key=lambda r: r["question"]); out += rng.sample(pool, n)
    return out


def docs(r):
    out = []
    for s in r["search_results"]:
        body = (s.get("short_text") or "").strip() or (s.get("snippet") or "").strip()
        if not body:
            continue
        out.append(f"Title: {s.get('title') or ''}\nDate: {s.get('date') or 'unknown'}\n{body}"[:6000])
    return out[:DOC.MAX_DOCS]


def cached(key, fn):
    p = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    v = fn(); p.write_text(json.dumps(v), encoding="utf-8")
    return v


JUDGE = ("You grade answers to a question against a reference answer. Reply with JSON {\"correct\": true|false}. "
         "An answer is correct if it states the reference answer (wording may differ; extra correct detail is fine). "
         "It is wrong if it gives a different answer, or only says it does not know.")


def judge(up, q, gold, answers):
    if not gold.strip() or not answers or answers == ["unknown"]:
        return None if not gold.strip() else False
    def call():
        text, u = up.chat([{"role": "system", "content": JUDGE},
                           {"role": "user", "content": f"Question: {q}\nReference answer: {gold}\nAnswer: {' | '.join(answers)}"}],
                          json_mode=True, reasoning=False, max_tokens=50)
        return {"text": text, "cost": float(u.get("cost") or 0)}
    j = cached("judge|" + q + "|" + gold + "|" + "|".join(answers), call)
    try:
        return bool(json.loads(j["text"])["correct"]), j["cost"]
    except Exception:  # noqa: BLE001
        return None, j["cost"]


def main():
    eng = DOC.Engine(ROOT / "models" / "api" / "documents_liminal.pt"); up = eng.up
    rows, cost = [], 0.0
    for r in sample():
        d = docs(r)
        res = cached("doc|" + r["question"], lambda: eng.answer(DOC.DocumentsRequest(question=r["question"], documents=d, verify=True)))
        cost += res["usage"]["cost"]
        row = {"question": r["question"], "type": r["conflict_type"], "source": r["source"], "gold": r["correct_answer"],
               "n_docs": len(d), "liminal": res["answers"], "llm_alone": res.get("llm_alone_answers"), "trust": res["trust"],
               "note": res.get("note"), "cost": res["usage"]["cost"]}
        for k in ("liminal", "llm_alone"):
            g = judge(up, r["question"], r["correct_answer"], row[k] or [])
            if isinstance(g, tuple):
                g, c = g; cost += c
            row[f"{k}_correct"] = g
        rows.append(row); print(json.dumps(row)[:400], flush=True)
    graded = [x for x in rows if x["liminal_correct"] is not None]
    summary = {"n": len(rows), "upstream_cost_usd": round(cost, 4),
               "graded": len(graded),
               "liminal_correct": sum(bool(x["liminal_correct"]) for x in graded),
               "llm_alone_correct": sum(bool(x["llm_alone_correct"]) for x in graded),
               "trust_by_type": {ct: dict(Counter(x["trust"] for x in rows if x["type"] == ct)) for ct in PLAN},
               "trusted_wrong": sum(x["trust"] == "trust" and x["liminal_correct"] is False for x in rows)}
    (OUT / "result.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
