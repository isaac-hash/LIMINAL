"""Re-run DeepSeek alone with a 48k thinking-token cap on every question where it did not finish (no parseable answer).

    python scripts/bigcap_rerun.py run --max-sec 150   (exit 3 = call again)
Prompts are each suite's own; results go to results/bigcap/responses.jsonl as "<suite>|<id>".
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, pickle, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402

OUT = ROOT / "results" / "bigcap"
CAP = 48000
MODEL = "deepseek/deepseek-v4.1-flash"


def resp(d):
    out = {}
    for l in open(ROOT / f"results/{d}/responses.jsonl", encoding="utf-8"):
        j = json.loads(l); out[j["job"]] = j
    return out


def unfinished():
    import heavy_suite as HS, real_world_suite as RW, uncertain_suite as US, workspace_llm as WL
    jobs = []
    res = resp("heavy_suite")
    for it in pickle.loads((ROOT / "results/heavy_suite/items.pkl").read_bytes()):
        if it["cat"] in ("logic", "pathway") and LC.parse_answer(res[f"deepseek_alone|{it['id']}"]["text"], it["options"]) is None:
            jobs.append(("heavy_suite", it["id"], HS.alone_msgs(it, False)))
    res = resp("uncertain_suite")
    for it in pickle.loads((ROOT / "results/uncertain_suite/items.pkl").read_bytes()):
        if LC.parse_answer(res[f"deepseek_alone|{it['id']}"]["text"], it["options"]) is None:
            jobs.append(("uncertain_suite", it["id"], US.alone_msgs(it)))
    res = resp("real_world_suite")
    for it in pickle.loads((ROOT / "results/real_world_suite/items.pkl").read_bytes()):
        if RW.parse_choice(res[f"deepseek_alone|{it['id']}"]["text"], it["options"]) is None:
            jobs.append(("real_world_suite", it["id"], RW.alone_msgs(it)))
    res = resp("workspace_llm")
    for it in pickle.loads((ROOT / "results/workspace_llm/items.pkl").read_bytes()):
        if WL.num(res[f"deepseek_alone|{it['id']}"]["text"]) is None:
            jobs.append(("workspace_llm", it["id"], WL.alone_msgs(it)))
    return jobs


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    key = LC.api_key(); cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp, encoding="utf-8")} if cp.exists() else set()
    spend = LC.Spend(OUT / "spend.json", a.budget)
    todo = [j for j in unfinished() if f"{j[0]}|{j[1]}" not in done]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}", flush=True)
    lock, t0 = threading.Lock(), time.time()

    def work(j):
        suite, iid, msgs = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return "skip"
        try:
            res = LC.call(key, MODEL, msgs, 0.0, reasoning=True, max_tokens=CAP)
        except Exception as e:  # noqa: BLE001
            return f"err {e}"
        spend.add(res["cost"])
        with lock, open(cp, "a", encoding="utf-8") as f:
            f.write(json.dumps({"job": f"{suite}|{iid}", **res}) + "\n")
        return "ok"

    st = {}
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for s in ex.map(work, todo):
            k = "err" if s.startswith("err") else s
            st[k] = st.get(k, 0) + 1
    print(f"[run] {st} spent ${spend.total:.3f}", flush=True)
    return 3 if st.get("ok", 0) < len(todo) else 0


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--max-sec", type=float, default=5); r.add_argument("--threads", type=int, default=40)
    r.add_argument("--budget", type=float, default=9.0)
    sp.add_parser("count")
    a = p.parse_args()
    if a.cmd == "count":
        import collections; print(collections.Counter(j[0] for j in unfinished())); return
    sys.exit(cmd_run(a) or 0)


if __name__ == "__main__":
    main()
