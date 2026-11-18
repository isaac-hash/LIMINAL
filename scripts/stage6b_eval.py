"""Stage 6B evaluation of learned-entity text models (valid + harder synthetic grid; never test).

For each run's best.pt (slot cap raised to ``--eval-slots`` so slots can grow):
  * valid at T1, T1held, T2, T3, T = 8: accuracy, tied subset, graph quality, and the
    entity metrics (mention F1, coreference pair F1, exact binding, role pointers);
  * ablations on valid T2: gold E and corrected E (placed on the learned slots), no
    edges, rewired relation scores, options swapped (learned option pointers swapped);
  * harder grid rendered at T2 (6/23, 14/32, 24/64, 48/128) at T = H and 2H, plus the
    14/32 and 48/128 cells rendered at T1held and T3 at T = H.

Usage: python -u scripts/stage6b_eval.py --runs RUN_DIR [...] --out FILE.json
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
TEXT_CELLS = [(14, 32), (48, 128)]


def _cell(cache, h, n, level):
    key = ("synth", h, n, level)
    if key not in cache:
        cache[key] = [encode_record(r) for r in
                      pt.render_split(generate_split(h, n, N_PER_CELL, seed=GEN_SEED), level, "synth")]
    return cache[key]


def _g(r):
    out = {"accuracy": r["accuracy"], "edge_f1": r["edge_slots"]["f1"], "graph_exact_frac": r["graph_exact_frac"]}
    if "entities" in r:
        e = r["entities"]
        out.update({"mention_f1": e["mentions"]["f1"], "coref_f1": e["coref_pairs"]["f1"],
                    "binding_exact_frac": e["binding_exact_frac"], "roles_acc": e["roles_acc_best_relabel"],
                    "slots_mean": e["slots_mean"]})
    return out


def eval_run(run: Path, cache: dict, eval_slots: int, cells=CELLS, text_cells=TEXT_CELLS) -> dict:
    model, meta = load_text_model(run / "best.pt")
    model.max_slots = eval_slots
    a = meta["args"]
    sup, level = a["sup"], a["level"]
    out = {"run": run.name, "level": level, "processor": a["processor"], "sup": sup, "lr": a["lr"],
           "random_steps": a["random_steps"], "roles": a.get("roles", "learned"), "best_epoch": meta["epoch"], "eval_slots": eval_slots,
           "valid": {}, "ablations": {}, "grid": {}}
    for lv in ["T1", "T1held", "T2", "T3"]:
        if ("valid", lv) not in cache:
            cache[("valid", lv)] = load_split("valid", lv)
        out["valid"][lv] = strip(evaluate(model, cache[("valid", lv)], 8, sup=sup))
    va = cache[("valid", level)]
    ent = out["valid"][level].get("entities")
    if ent and a.get("roles", "learned") == "learned":
        import itertools
        perm = list(itertools.permutations(range(3)))[ent["roles_best_relabel"]]
        model.option_ptrs = (perm[1], perm[2])          # pointers holding option 0 / option 1
        out["option_ptrs"] = list(model.option_ptrs)
    for src in ("gold", "corrected", "none"):
        out["ablations"][f"{src}_edges"] = strip(evaluate(model, va, 8, edge_source=src, sup=sup))
    out["ablations"]["rewired"] = strip(evaluate(model, va, 8, sup=sup, rewire_seed=0))
    out["ablations"]["options_swapped"] = strip(evaluate(model, va, 8, sup=sup, swap_options=True))
    for h, n in cells:
        for T in (h, 2 * h):
            out["grid"][f"T2_h{h}_n{n}_T{T}"] = _g(evaluate(model, _cell(cache, h, n, "T2"), T, bs=16, sup=sup))
        if (h, n) in text_cells:
            for lv in ("T1held", "T3"):
                out["grid"][f"{lv}_h{h}_n{n}_T{h}"] = _g(evaluate(model, _cell(cache, h, n, lv), h, bs=16, sup=sup))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-slots", type=int, default=256)
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    cache: dict = {}
    for run in map(Path, args.runs):
        if run.name in res:
            continue
        t = time.time()
        res[run.name] = eval_run(run, cache, args.eval_slots)
        out_path.write_text(json.dumps(res, indent=1))
        v = res[run.name]["valid"]
        print(run.name, {k: round(x["accuracy"], 4) for k, x in v.items()},
              {k: round(x["accuracy"], 3) for k, x in res[run.name]["grid"].items()}, f"[{time.time() - t:.0f}s]",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
