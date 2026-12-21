"""References per noise setting (BFS, independent and constraint-aware reasoners).

Resumable (cache per setting). python scripts/conf_noise_refs.py [--max-sec 150]
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prosqa_noisy import bfs_decision, constrained_decision, prob_decision  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/confidence_edges_noise")
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--max-sec", type=float, default=0)
    a = ap.parse_args()
    t0 = time.time(); torch.set_num_threads(4)
    for d in sorted((ROOT / a.root).iterdir()):
        if not d.is_dir():
            continue
        raw = pickle.loads((d / "_raw_4000_400_800.pkl").read_bytes())["test"]
        cp = d / "refs_cache.json"
        cache = json.loads(cp.read_text()) if cp.exists() else {}
        for i, r in enumerate(raw):
            if str(i) in cache:
                continue
            if a.max_sec and time.time() - t0 > a.max_sec:
                cp.write_text(json.dumps(cache)); print("[pause]", d.name, len(cache)); return 3
            s_c, k = constrained_decision(r, a.samples, torch.Generator().manual_seed(i))
            s_p, _ = prob_decision(r, 1000, np.random.default_rng(i))
            cache[str(i)] = {"bfs_clean": bfs_decision(r, "clean"), "bfs_binary": bfs_decision(r, "binary"),
                             "bfs_thresh": bfs_decision(r, "thresh"), "prob": s_p,
                             "constrained": s_p if s_c is None else s_c, "fallback": s_c is None}
        cp.write_text(json.dumps(cache))
        out = {k: float(np.mean([v[k] for v in cache.values()])) for k in next(iter(cache.values()))}
        out["false_per_ex"] = float(np.mean([sum(not m[3] for m in r["mentions"]) for r in raw]))
        out["true_missing"] = float(np.mean([1 - len({(s, t) for s, t, _, ok in r["mentions"] if ok}) / len(r["true_edges"]) for r in raw]))
        (d / "references.json").write_text(json.dumps(out, indent=2))
    print("[done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
