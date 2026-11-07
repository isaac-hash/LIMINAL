"""Automated pipeline orchestrator:
1. Waits for active Condition A training to complete (10 epochs in metrics.csv).
2. Runs Condition E training (Learned External Workspace, 10 epochs).
3. Evaluates Condition A on ProsQA test set.
4. Evaluates Condition E on ProsQA test set.
5. Generates the diagnostic comparison plots with plot_eval_curves.py.
6. Prints a side-by-side comparison summary.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

csv_path = Path("results/prosqa_cond_A/metrics.csv")
target_lines = 21  # 1 header + 10 old + 10 new epochs

print("\n" + "=" * 60)
print("  LIMINAL AUTOMATED BENCHMARK PIPELINE")
print("  Stage 1: Monitoring Condition A training progress...")
print("=" * 60 + "\n")

# 1. Wait for Condition A to finish
last_line_count = 0
while True:
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        line_count = len(lines)
        if line_count != last_line_count:
            last_line_count = line_count
            current_epoch = line_count - 11  # 11 lines prior to new run
            if current_epoch >= 0:
                print(f"  [Condition A] Completed epoch {current_epoch}/9  (total CSV rows: {line_count})")
                if current_epoch >= 9:
                    print("\n>>> Condition A training finished successfully!\n")
                    time.sleep(3)  # Allow final checkpoints to write out
                    break
    time.sleep(10)

def run_step(cmd_list, description):
    print("\n" + "=" * 60)
    print(f"  STARTING: {description}")
    print("  Command: " + " ".join(cmd_list))
    print("=" * 60 + "\n")
    res = subprocess.run(cmd_list, check=True)
    return res

# 2. Run Condition E Training
run_step([
    sys.executable, "scripts/train_benchmark.py",
    "--dataset", "prosqa",
    "--data_dir", "DATA/PROSQA",
    "--condition", "E",
    "--epochs", "10",
    "--batch_size", "32",
    "--out", "results/prosqa_cond_E"
], "Train Condition E (Learned External Workspace)")

# 3. Evaluate Condition A on ProsQA test set
run_step([
    sys.executable, "scripts/run_eval_benchmarks.py",
    "--dataset", "prosqa",
    "--data_dir", "DATA/PROSQA",
    "--conditions", "A",
    "--checkpoint", "results/prosqa_cond_A",
    "--out", "results/eval_prosqa_A"
], "Evaluate Condition A on Test Set")

# 4. Evaluate Condition E on ProsQA test set
run_step([
    sys.executable, "scripts/run_eval_benchmarks.py",
    "--dataset", "prosqa",
    "--data_dir", "DATA/PROSQA",
    "--conditions", "E",
    "--checkpoint", "results/prosqa_cond_E",
    "--out", "results/eval_prosqa_E"
], "Evaluate Condition E on Test Set")

# 5. Generate Diagnostic Plots
run_step([
    sys.executable, "scripts/plot_eval_curves.py",
    "--results",
    "results/eval_prosqa_A/prosqa_test_ablation.json",
    "results/eval_prosqa_E/prosqa_test_ablation.json",
    "--out", "results/eval_prosqa_plots"
], "Plot Accuracy vs. Hop Depth & Coconut Reference Curves")

# 6. Print final comparison summary
print("\n" + "=" * 60)
print("  FINAL BENCHMARK COMPARISON SUMMARY: PROSQA")
print("=" * 60)

try:
    with open("results/eval_prosqa_A/prosqa_test_ablation.json") as f:
        resA = json.load(f)["results"]
    with open("results/eval_prosqa_E/prosqa_test_ablation.json") as f:
        resE = json.load(f)["results"]

    print(f"  {'Hops':<8} {'Cond A (Internal)':<20} {'Cond E (Learned WS)':<22} {'Delta (E - A)'}")
    print("  " + "-" * 58)

    # Map by hop_depth
    mapA = {r["hop_depth"]: r["accuracy"] for r in resA}
    mapE = {r["hop_depth"]: r["accuracy"] for r in resE}

    all_hops = sorted(set(mapA.keys()) | set(mapE.keys()), key=lambda x: (x is None, x))
    for h in all_hops:
        accA = mapA.get(h, 0.0)
        accE = mapE.get(h, 0.0)
        diff = (accE - accA) * 100
        h_str = str(h) if h is not None else "all"
        sign = "+" if diff >= 0 else ""
        print(f"  {h_str:<8} {accA*100:>5.1f}%              {accE*100:>5.1f}%                {sign}{diff:.1f} pp")

    print("=" * 60 + "\n")
    print("All plots generated in: results/eval_prosqa_plots/\n")
except Exception as ex:
    print(f"Error printing summary table: {ex}")

