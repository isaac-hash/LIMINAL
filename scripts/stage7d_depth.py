"""Stage 7D depth sweep: full LIMINAL system vs GIN-max in the same system, many seeds.

For every run dir given (LIMINAL W2 and GIN-max W2, seeds 0..N-1) evaluate K = 4 episodes whose pages all
have inner depth H, for H = 6..13 (training saw H <= 8), on one fixed dev stream, learned halting, no step
budget. Writes ``depth_sweep.json`` and prints the per-depth table with a paired comparison:
  * per-seed accuracy and the across-seed mean / sd for each model,
  * the paired difference (LIMINAL - GIN) per depth with a 95% bootstrap interval over questions pooled
    across seeds (the same questions for every seed) and a seed-level sign count.

Usage: python -u scripts/stage7d_depth.py --out FILE.json RUN_DIR ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_budgeted import evaluate, load_budgeted_model  # noqa: E402
from scripts.train_paged import make_split  # noqa: E402

DEPTHS = (6, 8, 9, 10, 11, 12, 13)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args(argv)
    data = {h: make_split("depthsweep", args.n, "4,4", f"{h},{h}") for h in DEPTHS}
    res: dict = {"depths": list(DEPTHS), "runs": {}}
    t0 = time.time()
    for r in args.runs:
        run = Path(r)
        model, meta = load_budgeted_model(run / "best.pt")
        a = meta["args"]
        key = f"{ {'liminal': 'LIMINAL', 'gin_soft': 'GIN'}.get(a['processor'], a['processor']) }_s{a['seed']}"
        res["runs"][key] = {"run": run.name, "per_depth": {}}
        for h in DEPTHS:
            ev = evaluate(model, data[h], a["sup"], "free")
            ok = (np.array(ev["predictions"]) == np.array(ev["labels"])).astype(int).tolist()
            res["runs"][key]["per_depth"][h] = {"accuracy": ev["accuracy"], "span_ge1": ev["span_ge1"]["acc"],
                                                "n": ev["n"], "qid": ev["qid"], "correct": ok}
        print(key, {h: round(v["accuracy"], 3) for h, v in res["runs"][key]["per_depth"].items()},
              f"[{time.time() - t0:.0f}s]", flush=True)
    Path(args.out).write_text(json.dumps(res))
    rng = np.random.default_rng(0)
    print("\ndepth | LIMINAL mean (sd, n seeds) | GIN mean (sd) | diff [95% CI over questions] | seeds LIMINAL>GIN (paired by seed index)")
    for h in DEPTHS:
        L = {k: v["per_depth"][h] for k, v in res["runs"].items() if k.startswith("LIMINAL")}
        G = {k: v["per_depth"][h] for k, v in res["runs"].items() if k.startswith("GIN")}
        la, ga = [v["accuracy"] for v in L.values()], [v["accuracy"] for v in G.values()]
        if not la or not ga:
            continue
        lc = np.mean([v["correct"] for v in L.values()], 0)       # per-question accuracy over seeds
        gc = np.mean([v["correct"] for v in G.values()], 0)
        d = lc - gc
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        wins = sum(L[f"LIMINAL_s{s}"]["accuracy"] > G[f"GIN_s{s}"]["accuracy"] for s in range(20)
                   if f"LIMINAL_s{s}" in L and f"GIN_s{s}" in G)
        print(f"H={h:2d} | {np.mean(la):.3f} ({np.std(la):.3f}, {len(la)}) | {np.mean(ga):.3f} ({np.std(ga):.3f}) | "
              f"{d.mean():+.3f} [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}] | {wins}/{min(len(la), len(ga))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
