"""Does slot activity track edge confidence / reachability? (activity-gate runs)

    python scripts/conf_activity_analysis.py --out results/confidence_edges_followup
"""
from __future__ import annotations
import argparse, json, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prosqa_noisy import _reach  # noqa: E402


def rank(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); return (sums / cnt)[inv]


def spearman(a, b):
    ra, rb = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(score, y):
    y = np.asarray(y, bool); r = rank(np.asarray(score, float))
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/confidence_edges_followup")
    a = ap.parse_args(); out = ROOT / a.out
    raw = pickle.loads((out / "_raw_4000_400_800.pkl").read_bytes())["test"]
    res = {}
    for run in sorted(out.glob("*_act")):
        z = np.load(run / "test_activity.npz"); act = z["act"]
        meta = json.loads((run / "test_slots.json").read_text())
        eid = meta["entity_ids"]
        rows = defaultdict(list)
        for i, r in enumerate(raw):
            names = meta["names"][i]
            inc = defaultdict(list)
            for s, d, c, _ in r["mentions"]:
                inc[d].append(c)
            reach_true = _reach(r["num_nodes"], r["true_edges"], r["root"])
            for v in range(r["num_nodes"]):
                if v == r["root"]:
                    continue
                slot = eid[names[v]] % 32
                ev = 1 - np.prod([1 - c for c in inc[v]]) if inc[v] else 0.0
                rows["act"].append(act[i, slot]); rows["evidence"].append(ev)
                rows["reach"].append(v in reach_true)
        x = {k: np.array(v) for k, v in rows.items()}
        res[run.name] = {
            "nodes": int(len(x["act"])),
            "act_mean": float(x["act"].mean()), "act_std": float(x["act"].std()),
            "frac_act_gt_0.5": float((x["act"] > 0.5).mean()),
            "spearman_act_vs_incoming_confidence": spearman(x["act"], x["evidence"]),
            "auroc_act_predicts_truly_reachable": auroc(x["act"], x["reach"]),
            "auroc_incoming_confidence_predicts_reachable": auroc(x["evidence"], x["reach"]),
        }
    (out / "activity_analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
