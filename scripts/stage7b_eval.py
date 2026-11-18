"""Stage 7B evaluation of a budgeted paged model (valid + generated cells; never a test split).

For a run's best.pt, per cell (valid K2-4 H1-8; K8, K16, K32 chain for record pressure; K4 H12 for
deep pages), under three step conditions:
  free          no step budget (the model's own halting; W0: 12 fixed steps)
  budget        1.25 x the oracle's total steps, learned halting spends it (W0: equal share per page)
  budget_fixed  the same budget as an equal share per page (halting off)
Selection / store controls on valid and K8 (free steps):
  sel=random (same number of writes, random slots), sel=gold (the reached exits: ceiling for the
  read side), sel=topm (top-4 by gate, no threshold), record budget 2 / 8 instead of 4;
  empty store, other episode's store, read off, write off, pivot swap (re-file the answer's record).
Standard ablations (no edges, rewired, options swapped) and the official valid set as K=1.
Reference oracles at the same record budget come from scripts/stage7b_pressure.py.

Usage: python -u scripts/stage7b_eval.py --run RUN_DIR [--out FILE.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage7b_pressure import capped_oracle  # noqa: E402
from scripts.train_budgeted import evaluate, load_budgeted_model, strip  # noqa: E402
from scripts.train_paged import make_split  # noqa: E402
from src.data import prosqa_paged as pp  # noqa: E402

CELLS = {
    "valid K2-4 H1-8": dict(n=600, k="2,4", h="1,8", split="valid"),
    "K8": dict(n=300, k="8,8", h="1,8", split="cell", policy="mixed"),
    "K16": dict(n=150, k="16,16", h="1,8", split="cell", policy="mixed"),
    "K32 chain": dict(n=75, k="32,32", h="1,8", split="cell", policy="deepest", p_chain=1.0),
    "K4 H12": dict(n=300, k="4,4", h="12,12", split="cell"),
}
CONDS = ("free", "budget", "budget_fixed")


def cell_data(c: dict) -> list[dict]:
    kw = {k: v for k, v in c.items() if k in ("policy", "p_chain")}
    return make_split(c["split"], c["n"], c["k"], c["h"], **kw)


def short(r: dict) -> dict:
    keys = ("accuracy", "n", "span0", "span_ge1", "span_ge1_both_records", "steps_ratio", "steps_used_mean",
            "oracle_steps_mean", "sel_precision", "sel_recall")
    out = {k: r[k] for k in keys}
    out["by_span"], out["by_hops"] = r["by_span"], r["by_hops"]
    return out


def oracle_refs(eps: list[dict], cap: int) -> dict:
    rng = random.Random(0)
    out = {}
    for pol in ("all", "exits", "reached_exits", "random"):
        sc = [cr for e in eps for s, cr in capped_oracle(e, cap, pol, rng) if s >= 1]
        out[pol] = float(np.mean(sc))
    return out


def flip_test(model, eps, sup, base) -> dict:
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
        r = evaluate(model, sub, sup, "free", hook_factory=factory, score_turn=lambda b, t_star=t_star: t_star)
        qid += r["qid"]
        pred += r["predictions"]
        lab += r["labels"]
    pred, lab = np.array(pred), np.array(lab)
    was = np.array([base_pred[q] for q in qid])
    right = was == lab
    return {"n": int(len(pred)), "n_correct_before": int(right.sum()),
            "flip_rate_of_correct": float((pred[right] != was[right]).mean()) if right.any() else None,
            "accuracy_after_swap": float((pred == lab).mean())}


def controls(model, eps, sup) -> dict:
    out = {}
    base = evaluate(model, eps, sup, "free")
    out["baseline"] = short(base)
    for sel in ("random", "gold", "topm"):
        out[f"sel_{sel}"] = short(evaluate(model, eps, sup, "free", sel=sel))
    cap0 = model.cap
    try:
        for cap in (2, 8):
            model.cap = cap
            out[f"record_budget_{cap}"] = short(evaluate(model, eps, sup, "free"))
    finally:
        model.cap = cap0
    out["empty_store"] = short(evaluate(model, eps, sup, "free", hook_factory=lambda b: (lambda t, s, pg: s.emptied())))
    out["other_episode_store"] = short(evaluate(model, eps, sup, "free",
                                                hook_factory=lambda b: (lambda t, s, pg: s.other_episode())))
    out["read_off"] = short(evaluate(model, eps, sup, "free", read=False))
    out["write_off"] = short(evaluate(model, eps, sup, "free", write=False))
    out["pivot_swap"] = flip_test(model, eps, sup, base)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    run = Path(args.run)
    model, meta = load_budgeted_model(run / "best.pt")
    a = meta["args"]
    sup = a["sup"]
    res = {"run": run.name, "processor": a["processor"], "sup": sup, "persist": a["persist"], "cap": a["cap"],
           "best_epoch": meta["epoch"], "params": meta["params"], "cells": {}, "oracles": {}, "ablations": {},
           "controls": {}}
    t0 = time.time()
    data = {}
    merged = a.get("merged", False)
    if merged:
        from src.data.prosqa_stream import merge_per_question
    for name, c in CELLS.items():
        data[name] = cell_data(c)
        if merged:
            data[name] = merge_per_question(data[name], one_per_episode=True)
        res["oracles"][name] = {} if merged else oracle_refs(data[name], a["cap"])
        res["cells"][name] = {}
        for cond in CONDS:
            r = evaluate(model, data[name], sup, cond)
            res["cells"][name][cond] = short(r)
        print(name, {c: (round(v["accuracy"], 4), round(v["span_ge1"]["acc"], 4), round(v["steps_ratio"], 2))
                     for c, v in res["cells"][name].items()}, "oracle(reached_exits/all)",
              round(res["oracles"][name].get("reached_exits", 0), 3), round(res["oracles"][name].get("all", 0), 3),
              f"[{time.time() - t0:.0f}s]", flush=True)
    va = data["valid K2-4 H1-8"]
    for name, kw in (("no_edges", dict(no_edges=True)), ("rewired", dict(rewire_seed=0)),
                     ("options_swapped", dict(swap_options=True))):
        res["ablations"][name] = short(evaluate(model, va, sup, "free", **kw))
    print("ablations", {k: round(v["accuracy"], 4) for k, v in res["ablations"].items()}, flush=True)
    if model.use_store and not merged:
        for name in ("valid K2-4 H1-8", "K8"):
            res["controls"][name] = controls(model, data[name], sup)
            c = res["controls"][name]
            print("controls", name, {k: round(v["span_ge1"]["acc"], 4) for k, v in c.items() if "span_ge1" in v},
                  "flip", c["pivot_swap"], f"[{time.time() - t0:.0f}s]", flush=True)
    valid = json.loads((REPO / "DATA" / "PROSQA" / "prosqa_valid.json").read_text(encoding="utf-8"))
    off = [dict(pp.from_official(x), id=i) for i, x in enumerate(valid)]
    r = evaluate(model, off, sup, "free")
    res["official_valid_K1"] = {"accuracy": r["accuracy"], "n": r["n"]}
    print("official valid as K=1:", res["official_valid_K1"], flush=True)
    out = Path(args.out) if args.out else run / "stage7b_eval.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, f"[{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
