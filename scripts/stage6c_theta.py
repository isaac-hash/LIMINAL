"""Stage 6C.2 (diagnostic, eval only): does the identity-clustering threshold theta limit entity binding on deep cells?
Sweeps ``model.theta`` at evaluation on synthetic T2 cells at T = H for one 6B run. Not a tuned result: theta is not
selected on these cells; a real run would choose it on valid."""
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
from scripts.train_text import evaluate, load_split, load_text_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thetas", default="0.6,0.8,0.9,0.95")
    ap.add_argument("--cells", default="14:32,24:64")
    ap.add_argument("--edge-source", default="learned")
    args = ap.parse_args(argv)
    model, meta = load_text_model(Path(args.run) / "best.pt")
    model.max_slots = 256
    a = meta["args"]
    ent = evaluate(model, load_split("valid", a["level"]), 8, sup=a["sup"]).get("entities")
    if a.get("roles", "learned") == "learned" and ent:
        perm = list(itertools.permutations(range(3)))[ent["roles_best_relabel"]]
        model.option_ptrs = (perm[1], perm[2])
    cache, res, t0 = {}, {}, time.time()
    for th in (float(x) for x in args.thetas.split(",")):
        model.theta = th
        v = _g(evaluate(model, load_split("valid", a["level"]), 8, sup=a["sup"], edge_source=args.edge_source))
        res[f"theta{th}_valid"] = v
        for c in args.cells.split(","):
            h, n = (int(x) for x in c.split(":"))
            res[f"theta{th}_h{h}_n{n}_T{h}"] = g = _g(evaluate(model, _cell(cache, h, n, "T2"), h, bs=16, sup=a["sup"],
                                                                  edge_source=args.edge_source))
            print(f"theta {th} {h}/{n} T=H acc {g['accuracy']:.3f} binding {g.get('binding_exact_frac')} edgeF1 {g['edge_f1']:.3f} "
                  f"coref {g.get('coref_f1')} (valid acc {v['accuracy']:.3f}) [{time.time() - t0:.0f}s]", flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
