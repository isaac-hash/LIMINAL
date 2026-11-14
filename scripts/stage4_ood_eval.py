"""Stage 4: evaluate official-track checkpoints on harder synthetic ProsQA graphs.

Grid (300 examples per cell, generator seed 1234, every example in-degree-tied):
  A  in-distribution sanity  hops 3-6,  23 nodes,   T = 8
  B  longer proofs           hops 7-14, 32 nodes,   T in {8, 12, 16}
  C  more nodes than trained slots  hops 6, 48-128 nodes, slots grown to 64/128, T = 8
  D  long + large            hops 16/24, 64 nodes,  T in {8, 16, 32}
  E  steps scaled with hops  hops 7-24, T in {2H, 3H}   (added in Stage 4c)

Usage:
  python scripts/stage4_ood_eval.py --runs <run_dir> [<run_dir> ...] --tag stage3
Writes results/official/stage4_harder/<tag>_ood_results.json and prints a table.
Never touches the official test split.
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
from scripts.train_official import indegree_info, reverse_relation_facts  # noqa: E402
from src.data.prosqa_official import load_prosqa_official  # noqa: E402
from src.data.prosqa_synth import generate_split, write_split  # noqa: E402
from src.evaluation.official_eval import bfs_oracle, evaluate_official  # noqa: E402
from src.evaluation.ood import evaluate_confidence_halting, load_for_ood  # noqa: E402

OUT = REPO / "results/official/stage4_harder"
GEN_SEED = 1234
N_PER_CELL = 300

GRID = (
    [("A", h, 23, 8) for h in (3, 4, 5, 6)]
    + [("B", h, 32, t) for h in (7, 8, 10, 12, 14) for t in (8, 12, 16)]
    + [("C", 6, m, 8) for m in (48, 64, 96, 128)]
    + [("D", h, 64, t) for h in (16, 24) for t in (8, 16, 32)]
    # E (added in 4c): step count scaled with proof length, T in {2H, 3H}
    + [("E", h, 32, k * h) for h in (7, 8, 10, 12, 14) for k in (2, 3)]
    + [("E", h, 64, k * h) for h in (16, 24) for k in (2, 3)]
)


def slots_for(m: int) -> int:
    n = 32
    while n < m:
        n *= 2
    return n


def cell_records(hops: int, nodes: int):
    path = OUT / "data" / f"h{hops}_n{nodes}_synth.json"
    if not path.exists():
        write_split(path, generate_split(hops, nodes, N_PER_CELL, seed=GEN_SEED))
    fw = load_prosqa_official(path, num_slots=slots_for(nodes), seed=0, bidirectional=False)
    oracle = bfs_oracle(fw)["acc"]
    assert oracle == 1.0, f"BFS oracle {oracle} on {path.name}"
    assert all(v["tied"] for v in indegree_info(fw).values()), "in-degree shortcut not neutralised"
    return reverse_relation_facts(fw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cells", default="ABCD")
    ap.add_argument("--halting", action="store_true",
                    help="Also run hop-agnostic confidence halting (t_max=96, conf=0.99) per (hops, nodes).")
    args = ap.parse_args(argv)

    t0 = time.time()
    cache: dict = {}
    results = []
    for run in args.runs:
        run = run if run.is_absolute() else REPO / run
        vocab = torch.load(run / "vocab.pt", weights_only=False)
        for group, hops, nodes, steps in GRID:
            if group not in args.cells:
                continue
            key = (hops, nodes)
            if key not in cache:
                cache[key] = cell_records(hops, nodes)
            n_slots = slots_for(nodes)
            model, v = load_for_ood(run / "best.pt", vocab, num_slots=n_slots, reasoning_steps=steps)
            with torch.no_grad():
                acc = evaluate_official(model, cache[key], v, split_name="synth")["accuracy"]
            row = {"run": run.name, "group": group, "hops": hops, "nodes": nodes,
                   "slots": n_slots, "steps": steps, "n": len(cache[key]), "acc": acc}
            results.append(row)
            print(f"{run.name[:20]:20s} {group} h={hops:2d} nodes={nodes:3d} N={n_slots:3d} "
                  f"T={steps:2d} acc={acc:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        if args.halting:
            for hops, nodes in sorted({(h, m) for g, h, m, _ in GRID if g in args.cells}):
                key = (hops, nodes)
                if key not in cache:
                    cache[key] = cell_records(hops, nodes)
                model, v = load_for_ood(run / "best.pt", vocab, num_slots=slots_for(nodes))
                with torch.no_grad():
                    h = evaluate_confidence_halting(model, cache[key], v, t_max=96, conf=0.99)
                results.append({"run": run.name, "group": "halt", "hops": hops, "nodes": nodes,
                                "slots": slots_for(nodes), "steps": "halt", **h, "acc": h["accuracy"]})
                print(f"{run.name[:20]:20s} HALT h={hops:2d} nodes={nodes:3d} acc={h['accuracy']:.3f} "
                      f"mean_T={h['mean_halt_step']:.1f} never_conf={h['frac_never_confident']:.3f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.tag}_ood_results.json"
    out.write_text(json.dumps({"generator_seed": GEN_SEED, "n_per_cell": N_PER_CELL,
                               "runs": [str(r) for r in args.runs], "results": results}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
