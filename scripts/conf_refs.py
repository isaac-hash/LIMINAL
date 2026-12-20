"""Reference reasoners (no learning) on the confidence-edges test set + summary table.

    python scripts/conf_refs.py --out results/confidence_edges

Writes references.json and SUMMARY_TABLE.md into the output folder.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.prosqa_noisy import bfs_decision, distort, prob_decision  # noqa: E402


def refs(raw_test, samples: int = 2000) -> dict:
    out = {}
    rng = np.random.default_rng(0)
    for cond in ("clean", "binary", "thresh"):
        out[f"bfs_{cond}"] = float(np.mean([bfs_decision(r, cond) for r in raw_test]))
    for tag, power in (("", None), ("_over", 0.5), ("_under", 2.0)):
        data = raw_test if power is None else distort(raw_test, power)
        if power is not None:
            out[f"bfs_thresh{tag}"] = float(np.mean([bfs_decision(r, "thresh") for r in data]))
        res = [prob_decision(r, samples, rng) for r in data]
        out[f"prob_reasoner{tag}"] = float(np.mean([s for s, _ in res]))
        if power is None:
            p = np.array([pt for _, pt in res])
            conf = np.maximum(p, 1 - p)
            correct = (p > 0.5).astype(float) + 0.5 * (p == 0.5)
            out["prob_reasoner_mean_conf"] = float(conf.mean())
            out["prob_reasoner_accuracy_soft"] = float(correct.mean())
    # Difficulty strata: examples where BFS over all mentions is decisive vs a tie.
    out["frac_binary_bfs_tie"] = float(np.mean([bfs_decision(r, "binary") == 0.5 for r in raw_test]))
    out["mean_true_edges"] = float(np.mean([len(r["true_edges"]) for r in raw_test]))
    out["mean_mentions"] = float(np.mean([len(r["mentions"]) for r in raw_test]))
    out["mean_false_mentions"] = float(np.mean([sum(not m[3] for m in r["mentions"]) for r in raw_test]))
    out["frac_true_edges_missing"] = float(np.mean([1 - len({(s, d) for s, d, _, t in r["mentions"] if t}) / len(r["true_edges"]) for r in raw_test]))
    return out


def table(out_dir: Path, ref: dict) -> str:
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*/result.json"))]
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["condition"], r["processor"]), []).append(r)
    keys = ["test_acc", "test_acc_conf_over", "test_acc_conf_under", "test_ece", "ablation_no_edges",
            "ablation_shuffled_conf", "best_valid", "best_epoch"]
    lines = ["| condition | processor | seeds | " + " | ".join(keys) + " |",
             "|---|---|---|" + "---|" * len(keys)]
    for cond in ("clean", "binary", "thresh", "conf"):
        for proc in ("liminal", "gin"):
            rs = cells.get((cond, proc), [])
            if not rs:
                continue
            vals = []
            for k in keys:
                xs = [r[k] for r in rs if r.get(k) is not None]
                if not xs:
                    vals.append("–")
                elif k == "best_epoch":
                    vals.append(",".join(str(x) for x in xs))
                else:
                    vals.append(f"{np.mean(xs):.3f}" + (f" ± {np.std(xs):.3f}" if len(xs) > 1 else "")
                                + f" ({', '.join(f'{x:.3f}' for x in xs)})")
            lines.append(f"| {cond} | {proc} | {len(rs)} | " + " | ".join(vals) + " |")
    lines += ["", "References (no learning, same test set):", ""]
    lines += [f"- {k}: {v:.3f}" for k, v in ref.items()]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/confidence_edges")
    ap.add_argument("--raw", default="_raw_4000_400_800.pkl")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    rp = out / "references.json"
    if a.table_only and rp.exists():
        ref = json.loads(rp.read_text())
    else:
        raw = pickle.loads((out / a.raw).read_bytes())
        ref = refs(raw["test"], a.samples)
        rp.write_text(json.dumps(ref, indent=2))
    t = table(out, ref)
    (out / "SUMMARY_TABLE.md").write_text(t + "\n")
    print(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
