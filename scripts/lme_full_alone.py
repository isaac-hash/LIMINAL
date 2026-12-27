"""Baseline: DeepSeek reads the FULL LongMemEval-S history (~120k tokens) for every question; neutral judge."""
import concurrent.futures as cf, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import longmemeval_ku as L1, memory_v2 as V
data = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); (out / "cache").mkdir(parents=True, exist_ok=True)
budget, t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9, time.time()
def one(q):
    a = V.cached(out, "alone_full", q["question_id"], lambda: L1.alone(q))
    j = V.cached(out, "judge_" + hashlib.sha1(("j2|" + a["answer"]).encode()).hexdigest()[:10], q["question_id"], lambda: V.judge(q, a["answer"]))
    return {"ok": j["ok"], "cost": a["cost"] + j["cost"], "empty": not a["answer"].strip()}
todo = [q for q in data if not (out / "cache" / f"alone_full_{q['question_id']}.json").exists()]
with cf.ThreadPoolExecutor(8) as ex:
    futs = [ex.submit(one, q) for q in todo]
    for f in cf.as_completed(futs):
        f.result()
        if time.time() - t0 > budget:
            ex.shutdown(cancel_futures=True); print("[pause]"); raise SystemExit(3)
rows = [one(q) for q in data]
print(json.dumps({"n": len(rows), "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4),
                  "cost_usd": round(sum(r["cost"] for r in rows), 3), "empty_answers": sum(r["empty"] for r in rows)}))
