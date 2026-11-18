"""Stage 6C.1: parser vs processor on the deep 6B cells (no training, valid-style synthetic cells only).

6B reported "corrected" / "gold" edge ablations on valid only, so the deep-cell failure was not attributed.
For each 6B run and each deep T2 cell, evaluate at T = H and T = 2H with ``edge_source`` in
learned / corrected (learned slots, edges replaced by the gold edges on them, 0.99 / 0.01) / gold.
  corrected >> learned at the same T  -> the parser (edges or binding) limits depth
  corrected still at chance           -> the processor (training T range, step rate) or the slot binding
Usage: python -u scripts/stage6c_diag.py --out FILE.json RUN_DIR ...
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage6b_eval import _cell, _g  # noqa: E402
from scripts.train_text import evaluate, load_text_model  # noqa: E402

CELLS = [(6, 23), (14, 32), (24, 64), (48, 128)]
SOURCES = ("learned", "corrected", "gold")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-slots", type=int, default=256)
    args = ap.parse_args(argv)
    cache: dict = {}
    res: dict = {}
    t0 = time.time()
    for r in map(Path, args.runs):
        model, meta = load_text_model(r / "best.pt")
        model.max_slots = args.eval_slots
        a = meta["args"]
        sup = a["sup"]
        if a.get("roles", "learned") == "learned":
            from scripts.train_text import load_split
            va = load_split("valid", a["level"])
            ent = evaluate(model, va, 8, sup=sup).get("entities")
            if ent:
                perm = list(itertools.permutations(range(3)))[ent["roles_best_relabel"]]
                model.option_ptrs = (perm[1], perm[2])
        res[r.name] = {}
        for h, n in CELLS:
            data = _cell(cache, h, n, "T2")
            for T in (h, 2 * h):
                for src in SOURCES:
                    g = _g(evaluate(model, data, T, bs=16, sup=sup, edge_source=src))
                    res[r.name][f"h{h}_n{n}_T{T}_{src}"] = g
            print(r.name[:28], f"h{h}/n{n}", {f"T{T}": {s: round(res[r.name][f'h{h}_n{n}_T{T}_{s}']['accuracy'], 3)
                                                          for s in SOURCES} for T in (h, 2 * h)},
                  f"[{time.time() - t0:.0f}s]", flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
