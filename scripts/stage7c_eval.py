"""Stage 7C evaluation (valid + generated cells; never a test split).

Per cell (valid K2-4; K8, K16, K32 chain; K4 H12) and fetch budget (generous = reachable pages + 1,
tight = chain length + 1, none), with the model's own fetch order and with two controls at the same
budget: random order among candidates, and oracle order (a chain page when one is a candidate).
Reports accuracy (0.5 credit for a row that stops before the options' page), answered rate, and
fetches per chain page. Plus: store ablations (empty / other episode) and standard ablations.

Usage: python -u scripts/stage7c_eval.py --run RUN_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage7b_eval import CELLS, cell_data  # noqa: E402
from scripts.train_fetch import batches, evaluate, load_fetch_model  # noqa: E402
from src.data.prosqa_fetch import eligible  # noqa: E402


def short(r: dict) -> dict:
    return {k: r[k] for k in ("accuracy", "n", "answered", "acc_when_answered", "fetch_over_chain", "extra_fetches",
                              "fetches_mean", "chain_mean", "reachable_mean", "span_ge2", "by_span")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    model, meta = load_fetch_model(run / "best.pt")
    res = {"run": run.name, "args": meta["args"], "params": meta["params"], "best_epoch": meta["epoch"], "cells": {},
           "ablations": {}}
    t0 = time.time()
    data = {}
    for name, c in CELLS.items():
        data[name] = eligible(cell_data(c))
        res["cells"][name] = {}
        for budget in ("generous", "tight", "none"):
            for order in ("learned", "random", "oracle"):
                res["cells"][name][f"{budget}/{order}"] = short(evaluate(model, data[name], budget, order))
        v = res["cells"][name]
        print(name, {k: (round(x["accuracy"], 3), round(x["fetch_over_chain"], 2)) for k, x in v.items()},
              f"[{time.time() - t0:.0f}s]", flush=True)
    va = data["valid K2-4 H1-8"]
    for nm, kw in (("no_edges", dict(no_edges=True)), ("rewired", dict(rewire_seed=0))):
        res["ablations"][nm] = short(evaluate(model, va, "generous", "learned", **kw))
    print("ablations", {k: round(v["accuracy"], 3) for k, v in res["ablations"].items()}, flush=True)
    out = run / "stage7c_eval.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
