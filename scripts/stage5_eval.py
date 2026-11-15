"""Stage 5: evaluate baseline (and LIMINAL) checkpoints on the Stage 4 harder graphs.

Cells (same generator, seed and 300 questions per cell as Stage 4):
  A      hops 3-6, 23 nodes                       (in-distribution sanity)
  C      6 hops, 48-128 nodes                     (more nodes than trained slots)
  E      hops 7-24, T = 2H and 3H
  S      stress: T = H-1 / H / 128 at 8, 14, 24 hops; T = H / 2H at 32 (96 nodes), 48 (128 nodes)
Untied models have a fixed depth, so each (hops, nodes) pair is evaluated once,
at that depth (``steps`` recorded as "fixed").

Usage: python scripts/stage5_eval.py OUT.json RUN_DIR [RUN_DIR ...]
Never touches the official test split.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage4_ood_eval import cell_records, slots_for  # noqa: E402
from src.evaluation.official_eval import evaluate_official  # noqa: E402
from src.evaluation.ood import load_for_ood  # noqa: E402

CELLS = (
    [("A", h, 23, 8) for h in (3, 4, 5, 6)]
    + [("C", 6, m, 8) for m in (48, 64, 96, 128)]
    + [("E", h, 32, k * h) for h in (7, 8, 10, 12, 14) for k in (2, 3)]
    + [("E", h, 64, k * h) for h in (16, 24) for k in (2, 3)]
    + [("S", h, n, t) for h, n in ((8, 32), (14, 32), (24, 64)) for t in (h - 1, h, 128)]
    + [("S", h, n, t) for h, n in ((32, 96), (48, 128)) for t in (h, 2 * h)]
)


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    out_path, runs = REPO / args[0], [REPO / a for a in args[1:]]
    results, cache, t0 = [], {}, time.time()
    for run in runs:
        cfg = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))["model"]
        tied = cfg.get("processor", "liminal") == "liminal" or bool(cfg.get("processor_tied", True))
        vocab = torch.load(run / "vocab.pt", weights_only=False)
        seen = set()
        for group, hops, nodes, steps in CELLS:
            if not tied:
                if (hops, nodes) in seen:
                    continue
                seen.add((hops, nodes))
            key = (hops, nodes)
            if key not in cache:
                cache[key] = cell_records(hops, nodes)
            model, v = load_for_ood(run / "best.pt", vocab, num_slots=slots_for(nodes),
                                    reasoning_steps=steps if tied else None)
            with torch.no_grad():
                acc = evaluate_official(model, cache[key], v, split_name="synth")["accuracy"]
            row = {"run": run.name, "group": group, "hops": hops, "nodes": nodes,
                   "steps": steps if tied else "fixed", "n": len(cache[key]), "acc": acc}
            results.append(row)
            print(f"{run.name[:26]:26s} {group} h={hops:2d} n={nodes:3d} T={row['steps']} acc={acc:.3f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    out_path.write_text(json.dumps({"runs": [r.name for r in runs], "results": results}, indent=1))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
