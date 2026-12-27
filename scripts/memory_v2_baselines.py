"""Rules on the SAME cached extraction as memory_v2 (pass 1, exact mentions): latest wins, latest firm. Answers that
differ from v2's are judged with the same neutral judge; equal answers reuse v2's judgement."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import memory_v2 as V

out = Path(sys.argv[2]); data = {q["question_id"]: q for q in json.load(open(sys.argv[1]))}
rows = [json.loads(f.read_text()) for f in (out / "rows").glob("*.json")]
res = {"n": len(rows), "v2": sum(r["v2"] for r in rows), "alone": sum(r["alone"] for r in rows)}
for arm in ("latest_wins", "latest_firm"):
    ok = 0
    for r in rows:
        q = data[r["qid"]]; ex = json.loads((out / "cache" / f"extract_asc_{r['qid']}.json").read_text())
        m = sorted([x for x in ex["mentions"] if x["exact"]], key=lambda x: x["session"])
        if not m:
            ans = "This was not mentioned in our conversations."
        elif arm == "latest_wins":
            ans = m[-1]["value"]
        else:
            firm = [x for x in m if x["kind"] in V.FIRM]; ans = (firm or m)[-1]["value"]
        if V.norm(ans) == V.norm(r["answer"]):
            ok += r["v2"]
        else:
            h = hashlib.sha1(("j2|" + ans).encode()).hexdigest()[:10]
            ok += V.cached(out, f"judge_{h}", r["qid"], lambda: V.judge(q, ans))["ok"]
    res[arm] = ok
print(json.dumps(res))
