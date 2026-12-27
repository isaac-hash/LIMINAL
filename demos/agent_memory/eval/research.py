"""Getting memory `trust` under 2% errors: time-aware layer + confirmations + a conformally chosen threshold.
Every parameter and threshold is set on DEV users; TEST users are scored once. Over ALL questions (incl. silent ones).
Scores for 'trust' (higher = safer), each thresholded by conformal risk control (Clopper-Pearson, alpha 2%, delta 10%):
  rule         latest firm statement, its 'sure' flag, and value age (best rule from phase 2)
  liminal      memory-tuned LIMINAL confidence x still-current gate (phase 3)
  temporal     posterior of the time-aware layer for its top value
  hybrid       LIMINAL's pick, trusted by a calibrator (logistic regression on dev) over LIMINAL confidence, temporal
               posterior of LIMINAL's pick, P(unseen), confirmations, age since last assertion
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("MEMORY_MODEL", str(HERE.parents[2] / "results/memory_train/s0/best.pt"))
os.environ.setdefault("MEMORY_ENGINE", "decide2")
from memory.world import make_users, CATEGORICAL, NUMERIC  # noqa: E402
from memory.standard import visible, latest_firm  # noqa: E402
from memory.liminal_layer import ReliabilityTable, StillCurrent, decide, ASSERTIVE  # noqa: E402
from memory.temporal import Temporal, confirmations, UNSEEN  # noqa: E402

KEYS = ["city", "employer", "diet", "car", "dogs", "cats"]
VOCAB = {**{k: len(v) for k, v in CATEGORICAL.items()}, **{k: hi - lo + 1 for k, (lo, hi) in NUMERIC.items()}}


def rows(users, t2, sc, tm):
    out = []
    for u in users:
        lim = decide(u, KEYS, t2)
        for key in KEYS:
            vis = visible(u.mentions, key)
            if not vis:
                continue
            truth = u.final[key]
            post = tm.posterior(u, key)
            tpick = max((s for s in post if s != UNSEEN), key=lambda s: post[s])
            L = lim[key]; lpick = L["value"]
            firm, sure = latest_firm(vis)
            last = [v["session"] for v in vis if v["value"] == lpick and v["shown"] in ASSERTIVE]
            out.append({
                "truth": truth, "lim": lpick == truth, "tmp": tpick == truth, "firm": firm == truth,
                "f": [L["confidence"], float(L["trust"] == "trust"), post.get(lpick, 0.0), post.get(UNSEEN, 0.0),
                      min(confirmations(vis, lpick), 3) / 3, (u.sessions - 1 - max(last)) / 30 if last else 1.0,
                      sc(key, vis, lpick, u.sessions), float(tpick == lpick)],
                "s_rule": (1.0 if sure else 0.0) * sc(key, vis, firm, u.sessions),
                "s_lim": L["confidence"] * float(L["trust"] == "trust") * sc(key, vis, lpick, u.sessions),
                "s_tmp": post[tpick]})
    return out


def _log_binom_cdf(k, n, p):
    if p <= 0:
        return 0.0
    if p >= 1:
        return -math.inf if k < n else 0.0
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
             for i in range(k + 1)]
    m = max(terms)
    return m + math.log(sum(math.exp(t - m) for t in terms))


def cp_upper(k, n, delta=0.1):
    """Clopper-Pearson upper bound (one-sided, confidence 1-delta) on an error rate from k errors in n."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _log_binom_cdf(k, n, mid) > math.log(delta) else (lo, mid)
    return hi


def crc_threshold(scores, ok, alpha=0.02, points=200):
    """Lowest threshold (of `points` score quantiles) whose calibration error has a Clopper-Pearson upper bound
    <= alpha at 90% confidence: the most coverage that still carries the guarantee."""
    s = np.asarray(scores, float); o = np.asarray(ok, bool)
    best = None
    for thr in sorted(set(np.quantile(s, np.linspace(0, 1, points))), reverse=True):
        sel = o[s >= thr]
        if len(sel) and cp_upper(int((~sel).sum()), len(sel)) <= alpha:
            best = thr
    return best


def lane(scores, ok, thr):
    if thr is None:
        return {"coverage": 0.0, "error": None, "n": 0}
    sel = [o for s, o in zip(scores, ok) if s >= thr]
    return {"coverage": round(len(sel) / len(ok), 3), "error": round(sum(not o for o in sel) / max(len(sel), 1), 4), "n": len(sel)}


def main():
    import pickle, time
    dev = make_users(400, seed=101)
    t2 = ReliabilityTable().fit(dev, KEYS + ["pets_total"], v2=True)
    sc = StillCurrent().fit(dev, KEYS)
    tm = Temporal(VOCAB).fit(dev, KEYS)
    cache = HERE / "_rows"; cache.mkdir(exist_ok=True)
    # calibration users (thresholds only): CHUNKS x 250 users, seeds 404.., never dev (101) or test (202)
    t0, budget = time.time(), float(os.environ.get("BUDGET_S", "1e9"))
    parts = [("test", 202, 600)] + [(f"cal{k}", 404 + k, 250) for k in range(int(os.environ.get("CHUNKS", "8")))]
    for name, seed, n in parts:
        f = cache / f"{name}.pkl"
        if not f.exists():
            if time.time() - t0 > budget:
                print("[pause] run again"); raise SystemExit(3)
            f.write_bytes(pickle.dumps(rows(make_users(n, seed=seed), t2, sc, tm)))
    T = pickle.loads((cache / "test.pkl").read_bytes())
    D = [r for name, _, _ in parts[1:] for r in pickle.loads((cache / f"{name}.pkl").read_bytes())]
    # hybrid calibrator: logistic regression on dev features -> P(LIMINAL's pick is right)
    X = np.array([r["f"] for r in D]); y = np.array([r["lim"] for r in D], float)
    w = np.zeros(X.shape[1] + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(3000):
        p = 1 / (1 + np.exp(-Xb @ w)); w -= 0.5 * (Xb.T @ (p - y) / len(y) + 1e-3 * w)
    hyb = lambda R: list(1 / (1 + np.exp(-np.hstack([np.array([r["f"] for r in R]), np.ones((len(R), 1))]) @ w)))  # noqa: E731
    res = {"accuracy_test": {"rule": round(np.mean([r["firm"] for r in T]), 4), "liminal": round(np.mean([r["lim"] for r in T]), 4),
                             "temporal": round(np.mean([r["tmp"] for r in T]), 4)},
           "fitted": {"mention_accuracy": {k: round(v, 3) for k, v in tm.a.items()}, "change_rate": tm.c}}
    arms = {"rule": ("s_rule", "firm"), "liminal": ("s_lim", "lim"), "temporal": ("s_tmp", "tmp")}
    for name, (s, ok) in arms.items():
        thr = crc_threshold([r[s] for r in D], [r[ok] for r in D])
        res[name] = {"threshold": thr, "dev": lane([r[s] for r in D], [r[ok] for r in D], thr),
                     "test": lane([r[s] for r in T], [r[ok] for r in T], thr)}
    hd, ht = hyb(D), hyb(T)
    thr = crc_threshold(hd, [r["lim"] for r in D])
    res["hybrid (liminal pick)"] = {"threshold": None if thr is None else round(float(thr), 4),
                                    "dev": lane(hd, [r["lim"] for r in D], thr), "test": lane(ht, [r["lim"] for r in T], thr),
                                    "weights": [round(float(x), 3) for x in w]}
    for name in list(arms) + ["hybrid (liminal pick)"]:
        t = res[name]["test"]
        if t["n"]:
            k = round(t["error"] * t["n"]); res[name]["test"]["cp_upper_90"] = round(cp_upper(k, t["n"]), 4)
    (HERE / "research.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
