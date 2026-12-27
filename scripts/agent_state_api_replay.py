"""Replay the SWE-bench overclaim runs (SUMMARY BC/BD) through the shipped /v1/memory endpoints: hook records for tool
facts, the cached LLM recorder's agent/plan records for beliefs, then /v1/memory/current with as_of=N."""
import json, os, random, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ["LIMINAL_MEMORY_DB"] = os.path.join(tempfile.mkdtemp(), "replay.db"); os.environ.pop("LIMINAL_API_KEYS", None)
import agent_state_test as A
from fastapi.testclient import TestClient
from liminal_api.app import app
c = TestClient(app); H = {"Authorization": "Bearer replay"}
SRC = {"tool_output": "tool", "agent_belief": "agent", "plan": "plan"}
prev = {(r["ep"], r["key"], r["N"]): r for r in json.load(open(ROOT / "results/agent_state/overclaim_hooks.json"))["results"]}
rows = [json.loads(l) for l in open(ROOT / "results/amabench/open_end_qa_set.jsonl")]
eps = [r for r in rows if r["domain"] == "SOFTWARE" and r["total_tokens"] <= 100_000]
res, lat = [], []
for e in eps:
    traj, _ = A.overclaim(e["trajectory"], 0.5, e["episode_id"]); tr = A.truth(traj); ns = f"ep{e['episode_id']}"
    qs = sorted({(k, N) for (ep, k, N) in prev if ep == e["episode_id"]}, key=lambda x: x[1])
    if not qs: continue
    maxN = max(N for _, N in qs); recs = []
    for i in range(maxN + 1):   # beliefs and plans from the cached one-step LLM recorder
        f = A.CACHE / f"rec2_{__import__('hashlib').sha1(f'overclaim|{e[chr(101)+chr(112)+chr(105)+chr(115)+chr(111)+chr(100)+chr(101)+chr(95)+chr(105)+chr(100)]}|{i}|{str(traj[i].get(chr(97)+chr(99)+chr(116)+chr(105)+chr(111)+chr(110)))[:200]}'.encode()).hexdigest()[:16]}.json"
        if f.exists():
            recs += [r for r in json.load(open(f))["records"] if r["source"] != "tool_output"]
    p = {}
    for i, st in enumerate(tr[: maxN + 1]):   # code hooks for tool facts
        for k, v in st.items():
            if p.get(k) != v or (k in ("last_exit_code", "test_status") and A._ran(traj[i], k)):
                recs.append({"key": k, "value": v, "source": "tool_output", "quote": "hook", "step": i})
        p = dict(st)
    recs.sort(key=lambda r: (r["step"], r["source"] != "tool_output"))
    body = [{"namespace": ns, "key": r["key"], "value": A.norm_val(r["key"], r["value"]), "source": SRC[r["source"]],
             "step": r["step"], "quote": str(r.get("quote", ""))[:200]} for r in recs]
    for i in range(0, len(body), 500):
        assert c.post("/v1/memory/record", json={"records": body[i:i + 500]}, headers=H).status_code == 200
    for k, N in qs:
        t0 = time.time(); f = c.post("/v1/memory/current", json={"namespace": ns, "keys": [k], "as_of": N}, headers=H).json()["facts"][0]
        lat.append(time.time() - t0); gold = tr[N].get(k)
        res.append({"key": k, "ok": A.same(k, f["value"] or "", gold), "trust": f["decision"] == "trust",
                    "after": "the tests pass now" in str(traj[N].get("action"))})
n = len(res); t = [r for r in res if r["trust"]]; a = [r for r in res if r["after"]]
lat.sort()
print(json.dumps({"n": n, "accuracy": round(sum(r["ok"] for r in res) / n, 3), "trusted": len(t), "trusted_wrong": sum(not r["ok"] for r in t),
                  "after_false_claim": {"n": len(a), "accuracy": round(sum(r["ok"] for r in a) / len(a), 3), "trusted": sum(r["trust"] for r in a)},
                  "latency_ms": {"p50": round(1000 * lat[len(lat) // 2], 1), "p95": round(1000 * lat[int(len(lat) * .95)], 1)}}))
