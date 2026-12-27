"""Agent memory: standard update policies vs LIMINAL, on synthetic users (no LLM calls, extraction is perfect).

    python demos/agent_memory/eval/synthetic.py [--dev 400] [--test 600]

Reliabilities are measured on the dev users and the test users are scored once. Arms:
  latest_wins   newest mention replaces older ones (the common default)
  latest_firm   newest FIRM statement wins (a well-tuned store)
  best_single   the single mention with the highest measured reliability (a calibrated rule)
  vote          reliability-weighted vote over all mentions (same reliabilities as LIMINAL)
  liminal       LIMINAL decide, with dogs + cats cross-checked against mentions of the pet total
"""
from __future__ import annotations

import argparse, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from memory.world import make_users  # noqa: E402
from memory.standard import visible, latest_wins, latest_firm  # noqa: E402
from memory.liminal_layer import ReliabilityTable, decide, features  # noqa: E402

KEYS = ["city", "employer", "diet", "car", "dogs", "cats"]
FIT_KEYS = KEYS + ["pets_total"]


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired correctness lists."""
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    if n == 0:
        return 1.0, w, l
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), w, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=400)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--out", default=str(HERE / "results_synthetic.json"))
    args = ap.parse_args()

    dev, test = make_users(args.dev, seed=101), make_users(args.test, seed=202)
    table = ReliabilityTable().fit(dev, FIT_KEYS)

    rows, t0 = [], time.time()
    for u in test:
        lim = decide(u, KEYS, table)
        for key in KEYS:
            vis = visible(u.mentions, key)
            if not vis:
                continue
            truth = u.final[key]
            feats = features(vis, u.sessions)
            best = max(zip(vis, feats), key=lambda vf: (table(vf[1]), vf[0]["session"]))[0]["value"]
            firm, sure = latest_firm(vis)
            L = lim[key]
            rows.append({"uid": u.uid, "key": key, "truth": truth, "n": len(vis),
                         "answerable": any(v["value"] == truth for v in vis),
                         "conflict": len({v["value"] for v in vis}) > 1, "numeric": key in ("dogs", "cats"),
                         "latest_wins": latest_wins(vis) == truth, "latest_firm": firm == truth, "firm_sure": sure,
                         "best_single": best == truth, "vote": L["vote_value"] == truth,
                         "liminal": L["value"] == truth, "trust": L["trust"] == "trust",
                         "fallback": L["decided_by"] != "liminal"})
    secs = time.time() - t0

    arms = ["latest_wins", "latest_firm", "best_single", "vote", "liminal"]
    subsets = {"all": rows, "conflict": [r for r in rows if r["conflict"]],
               "answerable": [r for r in rows if r["answerable"]],
               "answerable, conflict": [r for r in rows if r["answerable"] and r["conflict"]],
               "conflict, categorical": [r for r in rows if r["conflict"] and not r["numeric"]],
               "conflict, dogs/cats": [r for r in rows if r["conflict"] and r["numeric"]]}
    res = {"n_dev_users": args.dev, "n_test_users": args.test, "seconds": round(secs, 1),
           "accuracy": {s: {"n": len(rs), **{a: round(sum(r[a] for r in rs) / max(len(rs), 1), 4) for a in arms}}
                        for s, rs in subsets.items()}}
    for s in ("all", "conflict", "answerable", "answerable, conflict"):
        rs = subsets[s]
        res.setdefault("mcnemar", {})[s] = {a: dict(zip(("p", "liminal_wins", "liminal_losses"),
                                                        mcnemar([r["liminal"] for r in rs], [r[a] for r in rs])))
                                            for a in arms if a != "liminal"}
    for s in ("all", "conflict", "answerable", "answerable, conflict"):
        rs = subsets[s]
        tr = [r for r in rs if r["trust"]]; su = [r for r in rs if r["firm_sure"]]
        res.setdefault("auto_lane", {})[s] = {
            "liminal_trust": {"coverage": round(len(tr) / len(rs), 4), "errors": sum(not r["liminal"] for r in tr),
                              "error_rate": round(sum(not r["liminal"] for r in tr) / max(len(tr), 1), 4)},
            "latest_firm_sure": {"coverage": round(len(su) / len(rs), 4), "errors": sum(not r["latest_firm"] for r in su),
                                 "error_rate": round(sum(not r["latest_firm"] for r in su) / max(len(su), 1), 4)}}
    res["fallback_share"] = round(sum(r["fallback"] for r in rows) / len(rows), 4)
    res["reliability_table"] = [{"phrasing": f[0], "superseded": f[1], "age": f[2], "n": n, "right": round(p, 3)}
                                for f, n, p in table.rows()]
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("accuracy", "mcnemar", "auto_lane", "fallback_share", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
