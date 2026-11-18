"""Stage 6A evaluation of trained text models (valid + harder synthetic grid; never test).

For each run's best.pt:
  * valid at every text level (T0 runs: T0 only; others: T1, T1held, T2, T3), T = 8,
    with learned edges, plus the in-degree-tied subset and graph quality;
  * ablations on valid at the training level: gold E (parser vs reasoner error),
    no edges, rewired pairs, options swapped;
  * harder grid at T2 (cells 6/23, 14/32, 24/64, 48/128; 300 each, Stage 4 seed), T = H and 2H.

Usage: python -u scripts/stage6_eval.py --runs RUN_DIR [RUN_DIR ...] --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage4_ood_eval import GEN_SEED, N_PER_CELL  # noqa: E402
from scripts.train_text import evaluate, load_split, load_text_model, strip  # noqa: E402
from src.data import prosqa_text as pt  # noqa: E402
from src.data.prosqa_synth import generate_split  # noqa: E402
from src.data.prosqa_text_batch import encode_record  # noqa: E402

CELLS = [(6, 23), (14, 32), (24, 64), (48, 128)]


def eval_run(run: Path, cells=CELLS, cache: dict | None = None) -> dict:
    cache = {} if cache is None else cache
    model, meta = load_text_model(run / "best.pt")
    a = meta["args"]
    sup, level = a["sup"], a["level"]
    out = {"run": run.name, "level": level, "processor": a["processor"], "sup": sup, "lr": a["lr"],
           "best_epoch": meta["epoch"], "valid": {}, "ablations": {}, "grid": {}}
    levels = ["T0"] if level == "T0" else ["T1", "T1held", "T2", "T3"]
    for lv in levels:
        if ("valid", lv) not in cache:
            cache[("valid", lv)] = load_split("valid", lv)
        out["valid"][lv] = strip(evaluate(model, cache[("valid", lv)], 8, sup=sup))
    va = cache[("valid", level)]
    out["ablations"]["gold_edges"] = strip(evaluate(model, va, 8, edge_source="gold", sup=sup))
    out["ablations"]["no_edges"] = strip(evaluate(model, va, 8, edge_source="none", sup=sup))
    out["ablations"]["rewired"] = strip(evaluate(model, va, 8, sup=sup, rewire_seed=0))
    out["ablations"]["options_swapped"] = strip(evaluate(model, va, 8, sup=sup, swap_options=True))
    for h, n in cells:
        key = ("synth", h, n)
        if key not in cache:
            cache[key] = [encode_record(r) for r in
                          pt.render_split(generate_split(h, n, N_PER_CELL, seed=GEN_SEED), "T2", "synth")]
        for T in (h, 2 * h):
            r = evaluate(model, cache[key], T, bs=32, sup=sup)
            out["grid"][f"h{h}_n{n}_T{T}"] = {"accuracy": r["accuracy"], "edge_f1": r["edge_slots"]["f1"],
                                             "graph_exact_frac": r["graph_exact_frac"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    cache: dict = {}
    for run in map(Path, args.runs):
        if run.name in res:
            continue
        t = time.time()
        res[run.name] = eval_run(run, cache=cache)
        out_path.write_text(json.dumps(res, indent=1))
        v = res[run.name]["valid"]
        print(run.name, {k: round(x["accuracy"], 4) for k, x in v.items()},
              {k: round(x["accuracy"], 3) for k, x in res[run.name]["grid"].items()}, f"[{time.time() - t:.0f}s]",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
