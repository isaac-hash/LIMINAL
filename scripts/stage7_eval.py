"""Stage 7A evaluation of a paged model (valid + generated cells; never a test split).

For a run's best.pt:
  * cells: in-distribution valid; K = 8 / 16 / 32 (trained on K <= 4); depth H = 12
    (trained on H <= 8); accuracy by span, and on the span >= 1 questions whose two
    region sources both have a record (record existence carries nothing there);
  * standard ablations on valid: no edges, rewired edges, options swapped;
  * workspace tests on valid and K = 8:
      empty the store before every read          -> chance at span >= 1, span 0 unchanged
      read off / write off                       -> same
      the store of another episode               -> chance at span >= 1
      right keys, payloads of another episode    -> chance at span >= 1
      record order shuffled                      -> no change
      pivot swap: the record of the portal the answer depends on is re-filed under the
        other option's region source (and vice versa) just before the question's page
                                                 -> the answer flips
      corrupt, then restore                      -> the original predictions
  * official ProsQA valid as single-page episodes (K = 1 anchor; in-degree not tied).

Usage: python -u scripts/stage7_eval.py --run RUN_DIR [--out FILE.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_paged import evaluate, load_paged_model, make_split, strip  # noqa: E402
from src.data import prosqa_paged as pp  # noqa: E402

CELLS = {
    "valid K2-4 H1-8": dict(n=600, k="2,4", h="1,8", steps=12, split="valid"),
    "K8": dict(n=300, k="8,8", h="1,8", steps=12, split="cell", policy="mixed"),
    "K16": dict(n=150, k="16,16", h="1,8", steps=12, split="cell", policy="mixed"),
    "K32 chain": dict(n=75, k="32,32", h="1,8", steps=12, split="cell", policy="deepest", p_chain=1.0),
    "K4 H12 T12": dict(n=300, k="4,4", h="12,12", steps=12, split="cell"),
    "K4 H12 T24": dict(n=300, k="4,4", h="12,12", steps=24, split="cell"),
    "K16 H12 T24": dict(n=100, k="16,16", h="12,12", steps=24, split="cell", policy="mixed"),
}


def cell_data(c: dict) -> list[dict]:
    kw = {k: v for k, v in c.items() if k in ("policy", "p_chain")}
    return make_split(c["split"], c["n"], c["k"], c["h"], **kw)


def short(r: dict) -> dict:
    out = {k: r[k] for k in ("accuracy", "n", "span0", "span_ge1", "span_ge1_both_records")}
    out["by_span"] = r["by_span"]
    return out


def flip_test(model, eps, steps, base) -> dict:
    """Pivot swap at one question turn at a time; only that turn is scored."""
    base_pred = dict(zip(base["qid"], base["predictions"]))
    k_max = max(e["K"] for e in eps)
    qid, pred, lab = [], [], []
    for t_star in range(1, k_max):
        sub = [e for e in eps if e["K"] > t_star and e["pages"][t_star]["question"]
               and e["pages"][t_star]["question"]["span"] >= 1]
        if not sub:
            continue

        def factory(b, t_star=t_star):
            def hook(t, store, pg):
                if t != t_star or store.size == 0:
                    return store
                rows = pg["has_q"] & (pg["span"] >= 1)
                r = torch.arange(len(rows))
                return store.swap_keys(pg["key"][r, pg["pivot_slot"].clamp(min=0)],
                                       pg["key"][r, pg["negsrc_slot"].clamp(min=0)], rows)
            return hook
        r = evaluate(model, sub, steps, hook_factory=factory, score_turn=lambda b, t_star=t_star: t_star)
        qid += r["qid"]
        pred += r["predictions"]
        lab += r["labels"]
    pred, lab = np.array(pred), np.array(lab)
    was = np.array([base_pred[q] for q in qid])
    right = was == lab
    return {"n": int(len(pred)), "n_correct_before": int(right.sum()),
            "flip_rate_of_correct": float((pred[right] != was[right]).mean()),
            "accuracy_after_swap": float((pred == lab).mean())}


def workspace_tests(model, eps, steps) -> dict:
    base = evaluate(model, eps, steps)
    out = {"baseline": short(base)}
    gen = torch.Generator().manual_seed(7)
    hooks = {
        "empty_store": lambda b: (lambda t, s, pg: s.emptied()),
        "other_episode_store": lambda b: (lambda t, s, pg: s.other_episode()),
        "other_episode_payloads": lambda b: (lambda t, s, pg: s.payload_from_other_episode()),
        "shuffled_records": lambda b: (lambda t, s, pg: s.shuffled(gen)),
    }
    for name, f in hooks.items():
        r = evaluate(model, eps, steps, hook_factory=f)
        out[name] = short(r)
        out[name]["predictions_changed"] = int((np.array(r["predictions"]) != np.array(base["predictions"])).sum())
    out["read_off"] = short(evaluate(model, eps, steps, read=False))
    out["write_off"] = short(evaluate(model, eps, steps, write=False))
    again = evaluate(model, eps, steps)                      # after the corrupted runs
    out["corrupt_then_restore_changed"] = int((np.array(again["predictions"]) != np.array(base["predictions"])).sum())
    out["pivot_swap"] = flip_test(model, eps, steps, base)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    run = Path(args.run)
    model, meta = load_paged_model(run / "best.pt")
    a = meta["args"]
    res = {"run": run.name, "processor": a["processor"], "sup": a["sup"], "use_store": not a["no_store"],
           "best_epoch": meta["epoch"], "params": meta["params"], "cells": {}, "ablations": {}, "workspace": {}}
    t0 = time.time()
    data = {}
    for name, c in CELLS.items():
        data[name] = cell_data(c)
        res["cells"][name] = short(evaluate(model, data[name], c["steps"]))
        print(name, {k: res["cells"][name][k] for k in ("accuracy", "span0", "span_ge1", "span_ge1_both_records")},
              f"[{time.time() - t0:.0f}s]", flush=True)
    va = data["valid K2-4 H1-8"]
    res["ablations"]["no_edges"] = short(evaluate(model, va, 12, no_edges=True))
    res["ablations"]["rewired"] = short(evaluate(model, va, 12, rewire_seed=0))
    res["ablations"]["options_swapped"] = short(evaluate(model, va, 12, swap_options=True))
    print("ablations", {k: round(v["accuracy"], 4) for k, v in res["ablations"].items()}, flush=True)
    if model.use_store:
        for name in ("valid K2-4 H1-8", "K8"):
            w = workspace_tests(model, data[name], CELLS[name]["steps"])
            res["workspace"][name] = w
            print("workspace", name, {k: (round(v["span_ge1"]["acc"], 4), round(v["span0"]["acc"], 4))
                                      for k, v in w.items() if isinstance(v, dict) and "span_ge1" in v},
                  "pivot_swap", w["pivot_swap"], "restore_changed", w["corrupt_then_restore_changed"], flush=True)
    valid = json.loads((REPO / "DATA" / "PROSQA" / "prosqa_valid.json").read_text(encoding="utf-8"))
    off = [dict(pp.from_official(x), id=i) for i, x in enumerate(valid)]
    r = evaluate(model, off, 12)
    res["official_valid_K1"] = {"accuracy": r["accuracy"], "n": r["n"]}
    print("official valid as K=1 (T=12):", res["official_valid_K1"], flush=True)
    out = Path(args.out) if args.out else run / "stage7_eval.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, f"[{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
