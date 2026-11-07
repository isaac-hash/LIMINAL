"""Execute Condition B (Always-On External Workspace) pipeline:
1. Train Condition B (10 epochs on ProsQA).
2. Evaluate Condition B on ProsQA test set across hop depths.
3. Generate 3-way comparative plots (A vs B vs E).
4. Print summary comparison table.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_step(cmd_list, description):
    print("\n" + "=" * 60)
    print(f"  STARTING: {description}")
    print("  Command: " + " ".join(cmd_list))
    print("=" * 60 + "\n")
    res = subprocess.run(cmd_list, check=True)
    return res


print("\n" + "=" * 60)
print("  LIMINAL BENCHMARK PIPELINE — CONDITION B (ALWAYS-ON)")
print("=" * 60 + "\n")

# 1. Train Condition B
run_step([
    sys.executable, "scripts/train_benchmark.py",
    "--dataset", "prosqa",
    "--data_dir", "DATA/PROSQA",
    "--condition", "B",
    "--epochs", "10",
    "--batch_size", "32",
    "--out", "results/prosqa_cond_B"
], "Train Condition B (Always-On External Workspace)")

# 2. Evaluate Condition B on Test Set
run_step([
    sys.executable, "scripts/run_eval_benchmarks.py",
    "--dataset", "prosqa",
    "--data_dir", "DATA/PROSQA",
    "--conditions", "B",
    "--checkpoint", "results/prosqa_cond_B",
    "--out", "results/eval_prosqa_B"
], "Evaluate Condition B on Test Set")

# 3. Plot 3-way comparison (A vs B vs E)
run_step([
    sys.executable, "scripts/plot_eval_curves.py",
    "--results",
    "results/eval_prosqa_A/prosqa_test_ablation.json",
    "results/eval_prosqa_B/prosqa_test_ablation.json",
    "results/eval_prosqa_E/prosqa_test_ablation.json",
    "--out", "results/eval_prosqa_plots"
], "Generate 3-Way Comparative Plots (A vs B vs E)")

# 4. Copy plots to artifact directory
artifact_dir = Path(r"C:\Users\user\.gemini\antigravity\brain\8156d3a1-2c08-498b-86ff-5991b0584883")
if artifact_dir.exists():
    for p in Path("results/eval_prosqa_plots").glob("*.png"):
        shutil.copy2(p, artifact_dir / p.name)
    print(f"Copied updated plots to artifact directory: {artifact_dir}")

# 5. Output Summary Table
print("\n" + "=" * 65)
print("  FINAL 3-WAY BENCHMARK COMPARISON SUMMARY: PROSQA")
print("=" * 65)

try:
    with open("results/eval_prosqa_A/prosqa_test_ablation.json") as f:
        resA = json.load(f)["results"]
    with open("results/eval_prosqa_B/prosqa_test_ablation.json") as f:
        resB = json.load(f)["results"]
    with open("results/eval_prosqa_E/prosqa_test_ablation.json") as f:
        resE = json.load(f)["results"]

    mapA = {r["hop_depth"]: r["accuracy"] for r in resA}
    mapB = {r["hop_depth"]: r["accuracy"] for r in resB}
    mapE = {r["hop_depth"]: r["accuracy"] for r in resE}

    print(f"  {'Hops':<6} {'Cond A (Internal)':<18} {'Cond B (Always-On)':<19} {'Cond E (Learned)':<16} {'Delta (B - A)'}")
    print("  " + "-" * 72)

    all_hops = sorted(set(mapA.keys()) | set(mapB.keys()) | set(mapE.keys()), key=lambda x: (x is None, x))
    for h in all_hops:
        accA = mapA.get(h, 0.0) * 100
        accB = mapB.get(h, 0.0) * 100
        accE = mapE.get(h, 0.0) * 100
        diff_ba = accB - accA
        sign_ba = "+" if diff_ba >= 0 else ""
        h_str = str(h) if h is not None else "all"
        print(f"  {h_str:<6} {accA:>5.1f}%             {accB:>5.1f}%              {accE:>5.1f}%           {sign_ba}{diff_ba:.1f} pp")

    print("=" * 75 + "\n")
except Exception as ex:
    print(f"Error printing summary table: {ex}")

