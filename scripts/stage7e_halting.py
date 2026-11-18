"""Stage 7E.1: is LIMINAL's depth lead a processor effect or a halting effect?

Re-evaluates the existing Stage 7D depth-sweep runs (LIMINAL W2 and GIN-max W2, seeds 0-9) at inner depth H
under three step conditions on the same fixed dev stream as ``stage7d_depth.py``:
  free       learned halting (what 7D.1 reported)
  gold_halt  every page runs exactly its gold fixed-point step count (halting taken out, perfect schedule)
  fixed:24   24 steps on every page, no halting (T_MAX; checks that extra steps do not hurt)
No training, no test data. Usage: python -u scripts/stage7e_halting.py --out FILE.json RUN_DIR ...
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

DEPTHS = (8, 10, 11, 12, 13)
CONDS = ("free", "gold_halt", "fixed:24")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args(argv)
    data = {h: make_split("depthsweep", args.n, "4,4", f"{h},{h}") for h in DEPTHS}
    res: dict = {"depths": list(DEPTHS), "conds": list(CONDS), "runs": {}}
    t0 = time.time()
    for r in args.runs:
        run = Path(r)
        model, meta = load_budgeted_model(run / "best.pt")
        a = meta["args"]
        key = f"{ {'liminal': 'LIMINAL', 'gin_soft': 'GIN'}.get(a['processor'], a['processor']) }_s{a['seed']}"
        res["runs"][key] = {"run": run.name, "acc": {}}
        for h in DEPTHS:
            res["runs"][key]["acc"][h] = {}
            for c in CONDS:
                ev = evaluate(model, data[h], a["sup"], c)
                res["runs"][key]["acc"][h][c] = {"acc": ev["accuracy"], "steps_ratio": ev["steps_ratio"]}
        print(key, {h: {c: round(v["acc"], 3) for c, v in d.items()} for h, d in res["runs"][key]["acc"].items()},
              f"[{time.time() - t0:.0f}s]", flush=True)
        Path(args.out).write_text(json.dumps(res))
    print("\nH | cond | LIMINAL mean (sd) | GIN mean (sd) | LIMINAL-GIN | seeds L>G")
    for h in DEPTHS:
        for c in CONDS:
            L = {k: v["acc"][h][c]["acc"] for k, v in res["runs"].items() if k.startswith("LIMINAL")}
            G = {k: v["acc"][h][c]["acc"] for k, v in res["runs"].items() if k.startswith("GIN")}
            if not L or not G:
                continue
            w = sum(L[f"LIMINAL_s{s}"] > G[f"GIN_s{s}"] for s in range(20) if f"LIMINAL_s{s}" in L and f"GIN_s{s}" in G)
            print(f"H={h:2d} {c:9s} | {np.mean(list(L.values())):.3f} ({np.std(list(L.values())):.3f}) | "
                  f"{np.mean(list(G.values())):.3f} ({np.std(list(G.values())):.3f}) | "
                  f"{np.mean(list(L.values())) - np.mean(list(G.values())):+.3f} | {w}/{min(len(L), len(G))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
