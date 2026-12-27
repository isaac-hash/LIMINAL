"""Phase 1 of the memory fix: why are LIMINAL's `trust` labels wrong on memory, and what threshold would fix it?

Classifies every `trust` error by cause (using the generator's hidden truth, never shown to the memory layer):
  silent     the current value was never mentioned (no reasoner can pick it)
  stale      the pick was the user's true value at an earlier time (old values repeated)
  slip       the pick came only from slips or announced changes that fell through
  other      plans, guesses, third-party views, hypotheticals
Then sweeps a confidence threshold for `trust` on the DEV users and reports it on TEST once.
"""
from __future__ import annotations

import json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from memory.world import make_users  # noqa: E402
from memory.standard import visible  # noqa: E402
from memory.liminal_layer import ReliabilityTable, decide  # noqa: E402

KEYS = ["city", "employer", "diet", "car", "dogs", "cats"]


def rows_for(users, table):
    out = []
    for u in users:
        lim = decide(u, KEYS, table)
        for key in KEYS:
            vis = visible(u.mentions, key)
            if not vis:
                continue
            L, truth = lim[key], u.final[key]
            ms = [u.mentions[v["i"]] for v in vis]
            backing = [m for m in ms if m.value == L["value"]]
            history = [m.true_then for m in ms]
            if not any(v["value"] == truth for v in vis):
                cause = "silent"
            elif L["value"] in history and L["value"] != truth:
                cause = "stale"
            elif backing and all(m.kind in ("misstatement", "update") and m.value != m.true_then for m in backing):
                cause = "slip"
            else:
                cause = "other"
            out.append({"key": key, "right": L["value"] == truth, "trust": L["trust"] == "trust",
                        "conf": L["confidence"], "cause": cause if L["value"] != truth else "",
                        "answerable": any(v["value"] == truth for v in vis), "n_backing": len(backing),
                        "age_last_firm": min([u.sessions - 1 - v["session"] for v in vis
                                              if v["shown"] in ("update", "correction", "fell_through")] or [99])})
    return out


def lane(rows, thr):
    t = [r for r in rows if r["trust"] and r["conf"] >= thr]
    return len(t) / max(len(rows), 1), sum(not r["right"] for r in t) / max(len(t), 1)


def main():
    dev, test = make_users(400, seed=101), make_users(600, seed=202)
    table = ReliabilityTable().fit(dev, KEYS + ["pets_total"])
    dv, ts = rows_for(dev, table), rows_for(test, table)
    res = {}
    for name, rows in (("dev", dv), ("test", ts)):
        errs = [r for r in rows if r["trust"] and not r["right"]]
        res[name] = {"questions": len(rows), "trust": sum(r["trust"] for r in rows), "trust_errors": len(errs),
                     "causes": dict(Counter(r["cause"] for r in errs)),
                     "error_rate_all": round(len(errs) / max(sum(r["trust"] for r in rows), 1), 4),
                     "error_rate_answerable": round(lane([r for r in rows if r["answerable"]], 0)[1], 4)}
    # threshold chosen on DEV only: the lowest confidence giving <2% trust errors on all dev questions
    grid = [x / 100 for x in range(80, 100)] + [0.995, 0.999]
    sweep = [(t, *lane(dv, t)) for t in grid]
    pick = next((t for t, cov, err in sweep if err < 0.02), None)
    res["dev_sweep"] = [{"thr": t, "coverage": round(c, 3), "error": round(e, 4)} for t, c, e in sweep]
    res["chosen_threshold"] = pick
    if pick is not None:
        for name, rows in (("dev", dv), ("test", ts)):
            c, e = lane(rows, pick); ca, ea = lane([r for r in rows if r["answerable"]], pick)
            res[f"{name}_at_threshold"] = {"coverage_all": round(c, 3), "error_all": round(e, 4),
                                           "coverage_answerable": round(ca, 3), "error_answerable": round(ea, 4)}
    Path(HERE / "diagnose.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "dev_sweep"}, indent=1))
    print("sweep", [(s["thr"], s["coverage"], s["error"]) for s in res["dev_sweep"][::3]])


if __name__ == "__main__":
    main()
