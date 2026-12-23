"""Frontier LLMs alone (Claude Opus 5.5, GPT-6.1 Sol; the newest that pass the account's zero-data-retention setting) on the public sets, scored the same way as Sonnet 5.5 and
DeepSeek alone, and compared question by question with DeepSeek extracts + LIMINAL.

    python scripts/frontier_check.py run --pilot 10      # first 10 questions of each set, per model
    python scripts/frontier_check.py run                 # everything (resumable; call repeatedly)
    python scripts/frontier_check.py score
Same prompts, reasoning on, temperature 1.0 and a 16k token cap, exactly as Sonnet 5.5 was run.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, pickle, sys, threading, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402
import uncertain_suite as US, real_world_suite as RW, workspace_llm as WL, ramdocs_llm as M  # noqa: E402

OUT = ROOT / "results" / "frontier"; OUT.mkdir(parents=True, exist_ok=True)
RESP = OUT / "responses.jsonl"
FM = {"opus": "anthropic/claude-opus-5.5", "gpt": "openai/gpt-6.1-sol"}
CAP = 16000
LOCK = threading.Lock()


def sets():
    us = pickle.loads((ROOT / "results/uncertain_suite/items.pkl").read_bytes())
    rw = pickle.loads((ROOT / "results/real_world_suite/items.pkl").read_bytes())
    wl = pickle.loads((ROOT / "results/workspace_llm/items.pkl").read_bytes())
    rd = [r for r in M.load() if r["split"] == "test"]
    return {
        "uncertain_claims": [(it["id"], US.alone_msgs(it), it) for it in us],
        "real_world": [(it["id"], RW.alone_msgs(it), it) for it in rw],
        "uncertain_arith": [(it["id"], WL.alone_msgs(it), it) for it in wl],
        "ramdocs": [(r["id"], M.concat_msgs(r), r) for r in sorted(rd, key=lambda r: r["id"])],
    }


def done():
    d = {}
    if RESP.exists():
        for l in open(RESP, encoding="utf-8"):
            j = json.loads(l); d[j["job"]] = j
    return d


def run(a):
    key = LC.api_key(); S = sets(); have = done()
    spend = LC.Spend(OUT / "spend.json", a.budget)
    jobs = []
    for name, rows in S.items():
        for k, (i, msgs, _) in enumerate(rows):
            if a.pilot and k >= a.pilot:
                break
            for mk in FM:
                j = f"{mk}|{name}|{i}"
                if j not in have:
                    jobs.append((j, mk, msgs))
    print(f"{len(jobs)} jobs to do, spent so far ${spend.total:.2f} of ${a.budget}")
    t0 = time.time()

    def work(job):
        j, mk, msgs = job
        if spend.over() or time.time() - t0 > a.max_sec:
            return None
        for att in range(3):
            try:
                s = time.time()
                res = LC.call(key, FM[mk], msgs, 1.0, reasoning=True, max_tokens=CAP)
                res["latency"] = time.time() - s; break
            except Exception as e:  # noqa: BLE001
                err = str(e)[:200]; time.sleep(2 + 3 * att)
        else:
            print("fail", j, err); return None
        spend.add(res["cost"])
        with LOCK, open(RESP, "a", encoding="utf-8") as f:
            f.write(json.dumps({"job": j, "text": res["text"], "cost": res["cost"], "latency": res["latency"],
                                "out_tokens": res["usage"].get("completion_tokens", 0)}) + "\n")
        return j

    with cf.ThreadPoolExecutor(a.threads) as ex:
        n = sum(1 for r in ex.map(work, jobs) if r)
    print(f"did {n}; spent ${spend.total:.2f}; {len(jobs) - n} left")


def judge(name, text, it):
    if name == "uncertain_claims":
        p = LC.parse_answer(text, it["options"]); return p is not None, p == it["label"]
    if name == "real_world":
        p = RW.parse_choice(text, it["options"]); return p is not None, p == it["label"]
    if name == "uncertain_arith":
        v = WL.num(text); return v is not None, v is not None and abs(v - it["w"]["answer"]) < 0.5
    p = M.parse_final(text); return p is not None, bool(M.correct(p, it))


def pair_scores():
    """DeepSeek extracts + LIMINAL per question (mean over seeds), and Sonnet / DeepSeek alone, from saved results."""
    out = {}
    for name, d, pk, sk, dk in (("uncertain_claims", "uncertain_suite", ["DeepSeek extracts -> LIMINAL (s0)", "DeepSeek extracts -> LIMINAL (s1)"], "Sonnet 5.5 alone (reasoning)", "DeepSeek alone (reasoning)"),
                                ("real_world", "real_world_suite", ["DeepSeek extracts -> LIMINAL (s0)", "DeepSeek extracts -> LIMINAL (s1)"], "Sonnet 5.5 alone (reasoning)", "DeepSeek alone (reasoning)"),
                                ("uncertain_arith", "workspace_llm", ["DeepSeek extracts -> LIMINAL workspace -> executor"], "Sonnet 5.5 alone (reasoning)", "DeepSeek alone (reasoning)")):
        per = json.loads((ROOT / f"results/{d}/per_item.json").read_text())
        ids = list(per[pk[0]])
        out[name] = {"pair": {i: float(np.mean([per[k][i] for k in pk])) for i in ids},
                     "sonnet": {i: float(v) for i, v in per[sk].items()}, "deepseek": {i: float(v) for i, v in per[dk].items()}}
    import ramdocs_exp as X
    R = {r["id"]: r for r in M.load()}; res = M.load_responses(); thr = json.loads((X.OUT / "sel_liminal.json").read_text())["thr"]
    G = {(g["r"]["id"], g["mk"]): g for g in X.graphs()}; ids = sorted(i for i, r in R.items() if r["split"] == "test")
    pr = [pickle.loads((ROOT / f"results/ramdocs/router/probs_test{s}.pkl").read_bytes()) for s in range(3)]
    out["ramdocs"] = {"pair": {i: float(np.mean([M.correct(X.answers(G[(i, "deepseek")], P[(i, "deepseek")], thr), R[i]) for P in pr])) for i in ids},
                      "sonnet": {i: float(M.correct(M.parse_final(res[f"sonnet_concat|{i}"]["text"]), R[i])) for i in ids if f"sonnet_concat|{i}" in res},
                      "deepseek": {i: float(M.correct(M.parse_final(res[f"deepseek_concat|{i}"]["text"]), R[i])) for i in ids}}
    return out


def score(a):
    S = sets(); have = done(); base = pair_scores(); table = []
    for name, rows in S.items():
        items = {i: it for i, _, it in rows}
        for mk in FM:
            got = {i: have[f"{mk}|{name}|{i}"] for i in items if f"{mk}|{name}|{i}" in have}
            if not got:
                continue
            ids = sorted(got)
            jd = {i: judge(name, got[i]["text"], items[i]) for i in ids}
            acc = {i: float(jd[i][1]) for i in ids}
            pr = base[name]["pair"]; c = [i for i in ids if i in pr]
            w = sum(1 for i in c if pr[i] > acc[i]); l = sum(1 for i in c if pr[i] < acc[i])
            row = {"set": name, "model": FM[mk], "n": len(ids), "acc": round(float(np.mean(list(acc.values()))), 3),
                   "finished": sum(1 for i in ids if jd[i][0]),
                   "usd_per_1k": round(1000 * float(np.mean([got[i]["cost"] for i in ids])), 2),
                   "latency_s": round(float(np.mean([got[i]["latency"] for i in ids])), 1),
                   "deepseek_liminal_same_qs": round(float(np.mean([pr[i] for i in c])), 3),
                   "liminal_better_worse": f"{w}/{l}"}
            for b in ("sonnet", "deepseek"):
                s = [i for i in ids if i in base[name][b]]
                if s:
                    row[f"{b}_same_qs"] = round(float(np.mean([base[name][b][i] for i in s])), 3); row[f"{b}_n"] = len(s)
            table.append(row); print(row)
    (OUT / "results.json").write_text(json.dumps(table, indent=1))


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--pilot", type=int, default=0); r.add_argument("--max-sec", type=float, default=150)
    r.add_argument("--threads", type=int, default=24); r.add_argument("--budget", type=float, default=8.0)
    sp.add_parser("score"); sp.add_parser("cascade"); sp.add_parser("signp")
    a = p.parse_args(); {"run": run, "score": score, "cascade": lambda a: cascade(), "signp": lambda a: signp()}[a.cmd](a)



def cascade():
    """RAMDocs test: DeepSeek alone + DeepSeek extracts -> LIMINAL; answer when they agree, else ask a frontier model.
    Same rule as ramdocs_router cascade_agree, with Opus 5.5 / GPT-6.1 Sol in place of Sonnet. Mean over 3 LIMINAL seeds."""
    import ramdocs_router as RR, ramdocs_exp as X
    from math import comb
    R = {r["id"]: r for r in M.load()}; res = M.load_responses(); have = done()
    thr = json.loads((X.OUT / "sel_liminal.json").read_text())["thr"]
    out = []
    for mk in ("opus", "gpt", "sonnet"):
        accs, costs, shares, rowsets = [], [], [], []
        for s in range(3):
            P = pickle.loads((ROOT / f"results/ramdocs/router/probs_test{s}.pkl").read_bytes())
            rows = RR.table("test", P, "deepseek", R, res, thr)
            for x in rows:
                if mk != "sonnet":
                    g = have[f"{mk}|ramdocs|{x['id']}"]
                    x["ok_son"] = M.correct(M.parse_final(g["text"]), R[x["id"]]); x["c_son"] = g["cost"]
            o = RR.route(rows, "cascade_agree"); accs.append(o["acc"]); costs.append(o["usd_per_1k"]); shares.append(o["share"]["son"])
            rowsets.append(rows)
        # cascade vs the frontier model alone, question by question (seed 0)
        rows = rowsets[0]
        casc = {x["id"]: x["ok_lim"] if x["agree"] else x["ok_son"] for x in rows}; alone = {x["id"]: x["ok_son"] for x in rows}
        w = sum(1 for i in casc if casc[i] and not alone[i]); l = sum(1 for i in casc if alone[i] and not casc[i])
        p = min(1.0, 2 * sum(comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0
        row = {"escalate_to": mk, "acc": round(float(np.mean(accs)), 3), "acc_sd": round(float(np.std(accs)), 3),
               "usd_per_1k": round(float(np.mean(costs)), 2), "share_escalated": round(float(np.mean(shares)), 2),
               "frontier_alone_acc": round(float(np.mean(list(alone.values()))), 3),
               "frontier_alone_usd_per_1k": round(1000 * float(np.mean([x["c_son"] for x in rows])), 2),
               "cascade_vs_alone_W_L_seed0": f"{w}/{l}", "sign_p": round(p, 4)}
        out.append(row); print(row)
    (OUT / "cascade.json").write_text(json.dumps(out, indent=1))


def signp():
    from math import comb
    have = done(); S = sets(); base = pair_scores(); rows = []
    for name, rws in S.items():
        items = {i: it for i, _, it in rws}
        for mk in FM:
            ids = [i for i in items if f"{mk}|{name}|{i}" in have and i in base[name]["pair"]]
            acc = {i: float(judge(name, have[f"{mk}|{name}|{i}"]["text"], items[i])[1]) for i in ids}
            pr = base[name]["pair"]
            # per seed for honesty: use rounded pair (majority of seeds); ties counted as half
            w = sum(1 for i in ids if pr[i] > 0.5 and acc[i] == 0); l = sum(1 for i in ids if pr[i] < 0.5 and acc[i] == 1)
            p = min(1.0, 2 * sum(comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0
            rows.append({"set": name, "model": FM[mk], "liminal_wins": w, "frontier_wins": l, "sign_p": round(p, 5)}); print(rows[-1])
    (OUT / "sign_tests.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
