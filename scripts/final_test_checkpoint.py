"""Score an existing run's best.pt on the official test split, exactly once.

For runs that were trained without --final-test. Refuses if the run already
has test_results.json, so a checkpoint is never scored on test twice.
Uses the run's own config (seed, direction, slots, reasoning_steps).

Usage: python scripts/final_test_checkpoint.py <run_dir> --i-understand-this-uses-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.train_official import _jsonable, final_test_eval, reverse_relation_facts  # noqa: E402
from src.data.prosqa_official import load_prosqa_official  # noqa: E402
from src.evaluation.official_eval import evaluate_official  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--i-understand-this-uses-test", dest="ok", action="store_true")
    args = ap.parse_args(argv)
    run = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    out = run / "test_results.json"
    if out.exists():
        raise SystemExit(f"{out} exists: this checkpoint was already scored on test")
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    off = cfg["official"]
    recs = load_prosqa_official(REPO / off["data_dir"] / off["test_file"],
                                num_slots=cfg["model"]["latent_slots"], seed=cfg["seed"],
                                bidirectional=off["bidirectional"])
    if off["relation_direction"] == "reversed":
        recs = reverse_relation_facts(recs)
    vocab = torch.load(run / "vocab.pt", weights_only=False)
    te = final_test_eval(args.ok, run / "best.pt", vocab, recs, evaluate_official,
                         off.get("eval_batch_size", 64))
    out.write_text(json.dumps(_jsonable(te), indent=2))
    per_hop = {h: round(v["acc"], 4) for h, v in te["per_hop"].items() if v["n"]}
    print(f"[test] {run.name}: accuracy={te['accuracy']:.4f} (n={te['n']}) per_hop={per_hop}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
