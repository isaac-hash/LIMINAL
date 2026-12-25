"""Evaluate the deep-trained checkpoints (SUMMARY AG): deep chains beyond the training depth, and the earlier sets.

    python scripts/eval_deep.py chain H [--strong]     # results/deep_train/eval_chain[_strong]/H<H>.json
    python scripts/eval_deep.py calib PART             # PART as in calibration_vs_gine.py; results/deep_train/eval_calib/
    python scripts/eval_deep.py report

Checkpoints: results/deep_train/{liminal,gine}_s0/best.pt. Chains up to 10 links were in training; 12-20 were not.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import calibration_vs_gine as CG  # noqa: E402

TAG = "_reach" if "--reach" in sys.argv else ""          # --reach: the reach-probe-trained checkpoints
CG.CK = {p: ROOT / f"results/deep_train/{p}_s0{TAG}/best.pt" for p in ("liminal", "gine")}
BASE = ROOT / "results" / "deep_train" / ("reach" if TAG else "")


def chain(H, strong):
    import deep_chain as DC
    DC.STRONG_CHAIN = strong
    DC.TS = (12, 24, 48, 96)
    if H >= 24:
        DC.TS = (48, 96)
    if H >= 30:
        DC.TS = (96, 160)
    DC.OUT = BASE / ("eval_chain_strong" if strong else "eval_chain"); DC.OUT.mkdir(parents=True, exist_ok=True)
    DC.run(H, 40 if H >= 30 else 80 if H >= 16 else 120)


def calib(part):
    import workspace_exp as W
    from liminal_api import decide as D
    W.N, W.G = 64, 12; D.N, D.G, D.MAX_FACTORS = 64, 12, 48
    out = BASE / "eval_calib"; out.mkdir(parents=True, exist_ok=True)
    for name in ("liminal", "gine"):
        items = CG.PARTS[part](name)
        (out / f"{part}_{name}.json").write_text(json.dumps(items))
        print(part, name, json.dumps(CG.metrics(items)), flush=True)


def report():
    rows = []
    for kind in ("eval_chain_strong", "eval_chain"):
        for f in sorted((BASE / kind).glob("H*.json"), key=lambda p: int(p.stem[1:])):
            r = json.loads(f.read_text())
            row = {"set": kind, "H": r["H"], "exact_post": r["exact_mean_posterior_by_distance"][-1]}
            for k, v in r.items():
                if k.startswith(("liminal_T", "gine_T")):
                    row[k] = v["acc_by_distance"][-1]; row[k + "_cw"] = max(v["confident_wrong_by_distance"])
            rows.append(row)
    for f in sorted((BASE / "eval_calib").glob("*_liminal.json")):
        part = f.stem.rsplit("_", 1)[0]
        A = json.loads(f.read_text()); B = json.loads((f.parent / f"{part}_gine.json").read_text())
        old_a = ROOT / f"results/calibration_vs_gine/{part}_liminal.json"
        rows.append({"set": "calib", "part": part, "liminal": CG.metrics(A), "gine": CG.metrics(B),
                     "shallow_liminal_before": CG.metrics(json.loads(old_a.read_text())) if old_a.exists() else None,
                     **CG.paired_boot(A, B, reps=300)})
    (BASE / "eval_report.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "chain":
        chain(int(sys.argv[2]), "--strong" in sys.argv)
    elif cmd == "calib":
        calib(sys.argv[2])
    else:
        report()
