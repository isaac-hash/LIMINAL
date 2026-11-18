"""Stage 7D: one evaluation for every model family on the same cells and questions.

``--split dev``   valid stream + the dev extrapolation cells (what Stage 7B used);
``--split test``  disjoint generated test streams (seeds "test" / "test_cell"), **scored once per run**:
                  a ``test_scored.json`` lock next to the checkpoint makes a second call refuse.

Run types are read from the checkpoint's saved args: paged / budgeted models (``scripts/train_budgeted.py``;
LIMINAL, GIN-max, persist, no-store L, merged U) and the fact-stream baselines (``scripts/train_stream.py``).
Cells: valid K2-4 H1-8; K8, K16, K32 chain (record pressure, span extrapolation); K4 H12 (depth). Reported:
accuracy over all questions, span >= 1, per span. Paged models also get the "budget" step condition (1.25 x oracle
steps), the equal-share control ("budget_fixed"), and component ablations on the dev split.

Usage: python -u scripts/stage7d_eval.py --run RUN_DIR --split dev|test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage7b_eval import CELLS, short  # noqa: E402
from scripts.train_paged import make_split  # noqa: E402
from src.data.prosqa_stream import make_samples, merge_per_question  # noqa: E402


def cell_eps(c: dict, split: str) -> list[dict]:
    name = {"valid": "valid", "cell": "cell"}[c["split"]] if split == "dev" else {"valid": "test", "cell": "test_cell"}[c["split"]]
    kw = {k: v for k, v in c.items() if k in ("policy", "p_chain")}
    return make_split(name, c["n"], c["k"], c["h"], **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    args = ap.parse_args(argv)
    run = Path(args.run)
    lock = run / "test_scored.json"
    if args.split == "test" and lock.exists():
        print(f"REFUSED: {run.name} was already scored on test ({lock})", file=sys.stderr)
        return 2
    import torch
    ck = torch.load(run / "best.pt", weights_only=False)
    a = ck["meta"]["args"]
    stream = "arch" in a
    res = {"run": run.name, "split": args.split, "kind": a.get("arch") or ("paged-" + a["processor"]), "args": a,
           "params": ck["meta"]["params"], "best_epoch": ck["meta"]["epoch"], "cells": {}}
    t0 = time.time()
    if stream:
        from scripts.train_stream import evaluate, load_stream_model
        model, _ = load_stream_model(run / "best.pt")
        steps = 12 if a["arch"] == "transformer" else None
        for name, c in CELLS.items():
            r = evaluate(model, make_samples(cell_eps(c, args.split)), bs=16, steps=steps)
            res["cells"][name] = {"free": {k: r[k] for k in ("accuracy", "n", "span0", "span_ge1", "by_span")}}
            print(name, round(r["accuracy"], 4), r["span_ge1"], f"[{time.time() - t0:.0f}s]", flush=True)
    else:
        from scripts.train_budgeted import evaluate, load_budgeted_model
        model, _ = load_budgeted_model(run / "best.pt")
        sup = a["sup"]
        for name, c in CELLS.items():
            eps = cell_eps(c, args.split)
            if a.get("merged"):
                eps = merge_per_question(eps, one_per_episode=True)
            res["cells"][name] = {}
            if a.get("merged"):      # U: the 4e recipe is given T (here the page's fixed-point step count), bs small: huge graphs
                res["cells"][name]["free"] = short(evaluate(model, eps, sup, "gold_halt", bs=8))
            else:
                for cond in ("free", "budget", "budget_fixed"):
                    res["cells"][name][cond] = short(evaluate(model, eps, sup, cond))
            v = res["cells"][name]
            print(name, {k: (round(x["accuracy"], 4), round(x["span_ge1"]["acc"] or 0, 4)) for k, x in v.items()},
                  f"[{time.time() - t0:.0f}s]", flush=True)
    out = run / f"stage7d_{args.split}.json"
    out.write_text(json.dumps(res, indent=1))
    if args.split == "test":
        lock.write_text(json.dumps({"scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "out": out.name}))
    print("wrote", out, f"[{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
