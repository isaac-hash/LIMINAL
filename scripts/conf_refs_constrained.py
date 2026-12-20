"""Structure-aware reference (constrained_decision) on the confidence-edges test set.

Resumable: per-example results are cached in <out>/constrained_cache.json, so it can be
run in short chunks (--max-sec). Prints the summary once every example is done.

    python scripts/conf_refs_constrained.py --out results/confidence_edges_v2
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prosqa_noisy import constrained_decision, distort, prob_decision  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/confidence_edges_v2")
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--max-sec", type=float, default=0)
    a = ap.parse_args()
    out = ROOT / a.out
    raw = pickle.loads((out / "_raw_4000_400_800.pkl").read_bytes())["test"]
    variants = {"": raw, "_over": distort(raw, 0.5), "_under": distort(raw, 2.0)}
    cp = out / "constrained_cache.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    t0 = time.time()
    torch.set_num_threads(4)
    for tag, data in variants.items():
        for i, r in enumerate(data):
            key = f"{tag}|{i}"
            if key in cache:
                continue
            if a.max_sec and time.time() - t0 > a.max_sec:
                cp.write_text(json.dumps(cache))
                print(f"[pause] {len(cache)}/{3 * len(raw)}")
                return 3
            gen = torch.Generator().manual_seed(i)
            s, k = constrained_decision(r, a.samples, gen)
            if s is None:  # too few accepted samples: fall back to the independent reasoner
                s, _ = prob_decision(r, 2000, np.random.default_rng(i))
                cache[key] = [s, k, 1]
            else:
                cache[key] = [s, k, 0]
    cp.write_text(json.dumps(cache))
    res = {}
    for tag in variants:
        rows = [cache[f"{tag}|{i}"] for i in range(len(raw))]
        res[f"constrained_reasoner{tag}"] = float(np.mean([x[0] for x in rows]))
        res[f"constrained_fallback_rate{tag}"] = float(np.mean([x[2] for x in rows]))
        res[f"constrained_median_accepted{tag}"] = float(np.median([x[1] for x in rows]))
    (out / "references_constrained.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
