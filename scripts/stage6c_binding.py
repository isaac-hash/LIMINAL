"""Stage 6C.2b: where do the binding errors come from? Identity-vector cosines of the 6B LIMINAL run on deep cells.

For every example: distinct lower-cased strings, gold entity of each (from the gold mention labels). Pairs of strings of the
SAME entity (singular / plural forms) should have cos > theta; pairs of DIFFERENT entities should have cos <= theta.
Reports the cosine quantiles of both classes and the error counts at theta = 0.6, per cell.
Usage: python -u scripts/stage6c_binding.py RUN_DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.stage6b_eval import _cell  # noqa: E402
from scripts.train_text import batches, collate_for, load_text_model  # noqa: E402


@torch.no_grad()
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="6:23,14:32,24:64")
    args = ap.parse_args(argv)
    model, meta = load_text_model(Path(args.run) / "best.pt")
    model.eval()
    res = {}
    for c in args.cells.split(","):
        h, n = (int(x) for x in c.split(":"))
        recs = _cell({}, h, n, "T2")
        same, diff, tot_ex, ex_err = [], [], 0, 0
        n_types_same = n_types_diff = 0
        for b in batches(recs, 16, False, coll=collate_for(model)):
            x_free = model.emb(b["tri"], b["tri_off"])
            z = F.normalize(model.ident(x_free), dim=-1)
            tok_ex, ty = b["tok_ex"].numpy(), b["tok_type"].numpy()
            g_tok, g_ex, g_ent = b["g_tok"].numpy(), b["g_ex"].numpy(), b["g_ent"].numpy()
            ent_of_tok = {int(t): (int(e), int(n_)) for t, e, n_ in zip(g_tok, g_ex, g_ent)}
            for e in range(len(b["ids"])):
                idx = np.nonzero(tok_ex == e)[0]
                _, first = np.unique(ty[idx], return_index=True)
                reps = idx[first]
                ents = [ent_of_tok.get(int(t), (e, -1))[1] for t in reps]
                keep = [i for i, v in enumerate(ents) if v >= 0]      # strings that are gold entity mentions
                Z = z[torch.tensor(reps[keep])].numpy()
                C = Z @ Z.T
                err = False
                for i in range(len(keep)):
                    for j in range(i + 1, len(keep)):
                        same_e = ents[keep[i]] == ents[keep[j]]
                        (same if same_e else diff).append(float(C[i, j]))
                        err |= (same_e and C[i, j] <= model.theta) or ((not same_e) and C[i, j] > model.theta)
                tot_ex += 1
                ex_err += int(err)
        s, d = np.array(same), np.array(diff)
        res[f"h{h}_n{n}"] = {
            "examples": tot_ex, "examples_with_any_error": ex_err, "theta": model.theta,
            "same_entity_pairs": len(s), "same_cos_quantiles(1,5,50)": np.percentile(s, [1, 5, 50]).round(3).tolist(),
            "split_errors(same<=theta)": int((s <= model.theta).sum()),
            "diff_entity_pairs": len(d), "diff_cos_quantiles(50,95,99,99.9,max)": np.percentile(d, [50, 95, 99, 99.9, 100]).round(3).tolist(),
            "merge_errors(diff>theta)": int((d > model.theta).sum())}
        print(c, json.dumps(res[f"h{h}_n{n}"]), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
