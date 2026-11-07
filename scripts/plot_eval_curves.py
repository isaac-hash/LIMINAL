"""Plot the four diagnostic curves from run_eval_benchmarks.py output.

Generates:
  1. Accuracy vs. hop depth  (one line per ablation condition)
  2. Per-condition summary bar chart
  3. LIMINAL (E) vs baseline (A) gap curve

Usage:
    python scripts/plot_eval_curves.py \\
        --results results/eval_prontoqa/prontoqa_test_ablation.json \\
        --out results/eval_prontoqa/plots/

    # Overlay multiple datasets on the same figure:
    python scripts/plot_eval_curves.py \\
        --results results/eval_prontoqa/prontoqa_test_ablation.json \\
                  results/eval_clutrr/clutrr_test_ablation.json \\
        --out results/eval_combined/plots/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# Condition display metadata
CONDITION_STYLE: dict[str, dict] = {
    "A": {"label": "A – internal only",  "color": "#2196F3", "ls": "-",  "marker": "o"},
    "B": {"label": "B – always on",      "color": "#FF9800", "ls": "--", "marker": "s"},
    "C": {"label": "C – read only",      "color": "#9C27B0", "ls": ":",  "marker": "^"},
    "D": {"label": "D – write only",     "color": "#F44336", "ls": "-.", "marker": "D"},
    "E": {"label": "E – learned (LIMINAL)", "color": "#4CAF50", "ls": "-",  "marker": "*"},
}


def _load_results(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_accuracy_vs_hop(results_list: list[dict], out_dir: Path) -> None:
    """Curve 1 & 3: accuracy vs. hop depth, one line per condition.
    Also highlights the A→E gap as a shaded region.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plots. pip install matplotlib")
        return

    for res in results_list:
        dataset  = res["dataset"]
        curves   = res["curves"]
        conds    = list(curves.keys())

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Accuracy vs. Hop Depth — {dataset.upper()}", fontsize=13)

        ax1 = axes[0]
        ax2 = axes[1]

        a_curve = curves.get("A")
        e_curve = curves.get("E")

        for cond, curve in curves.items():
            if not curve["x"]:
                continue
            style = CONDITION_STYLE.get(cond, {"label": cond, "color": "gray",
                                               "ls": "-", "marker": "o"})
            ax1.plot(curve["x"], [v * 100 for v in curve["acc"]],
                     label=style["label"],
                     color=style["color"],
                     linestyle=style["ls"],
                     marker=style["marker"],
                     linewidth=2, markersize=6)

        ax1.set_xlabel("Hop / Proof Depth (k)", fontsize=11)
        ax1.set_ylabel("Accuracy (%)", fontsize=11)
        ax1.set_title("All Ablation Conditions", fontsize=11)
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.35)
        ax1.set_ylim(0, 105)

        # Gap curve: E minus A
        if a_curve and e_curve and a_curve["x"] == e_curve["x"]:
            xs   = a_curve["x"]
            gaps = [(e - a) * 100 for e, a in zip(e_curve["acc"], a_curve["acc"])]
            ax2.bar(xs, gaps,
                    color=["#4CAF50" if g >= 0 else "#F44336" for g in gaps],
                    alpha=0.75, edgecolor="black", linewidth=0.5)
            ax2.axhline(0, color="black", linewidth=1)
            ax2.set_xlabel("Hop / Proof Depth (k)", fontsize=11)
            ax2.set_ylabel("Accuracy Gap: E − A (pp)", fontsize=11)
            ax2.set_title("LIMINAL Advantage Over Internal-Only", fontsize=11)
            ax2.grid(True, axis="y", alpha=0.35)
        else:
            ax2.text(0.5, 0.5, "Conditions A & E both required\nfor gap curve",
                     ha="center", va="center", transform=ax2.transAxes, fontsize=10)
            ax2.axis("off")

        plt.tight_layout()
        fname = out_dir / f"{dataset}_acc_vs_hop.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"  Saved: {fname}")
        plt.close(fig)


def plot_summary_bars(results_list: list[dict], out_dir: Path) -> None:
    """Curve 2: per-condition mean accuracy bar chart."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    for res in results_list:
        dataset = res["dataset"]
        raw     = res["results"]

        # Aggregate overall accuracy per condition
        agg: dict[str, tuple[int, int]] = {}
        for r in raw:
            cond = r["condition"]
            if cond not in agg:
                agg[cond] = (0, 0)
            correct, total = agg[cond]
            agg[cond] = (correct + r["n_correct"], total + r["n_examples"])

        conds  = sorted(agg.keys())
        accs   = [agg[c][0] / agg[c][1] * 100 if agg[c][1] > 0 else 0 for c in conds]
        colors = [CONDITION_STYLE.get(c, {}).get("color", "gray") for c in conds]
        labels = [CONDITION_STYLE.get(c, {}).get("label", c) for c in conds]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(range(len(conds)), accs, color=colors, alpha=0.85,
                      edgecolor="black", linewidth=0.6)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Mean Accuracy (%)", fontsize=11)
        ax.set_title(f"Workspace Ablation Summary — {dataset.upper()}", fontsize=12)
        ax.set_ylim(0, 105)
        ax.grid(True, axis="y", alpha=0.3)

        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.5,
                    f"{acc:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

        plt.tight_layout()
        fname = out_dir / f"{dataset}_ablation_summary.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"  Saved: {fname}")
        plt.close(fig)


def plot_coconut_comparison(results_list: list[dict], out_dir: Path) -> None:
    """Curve 4: LIMINAL vs. Coconut reference lines on ProntoQA / ProsQA."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # Coconut reference numbers from arXiv:2412.06769
    COCONUT_REF = {
        "prontoqa": {"coconut": 99.8, "cot": 98.8, "icot": 99.4},
        "prosqa":   {"coconut": 97.0, "cot": 77.5, "icot": 98.2},
    }

    for res in results_list:
        dataset = res["dataset"].lower()
        if dataset not in COCONUT_REF:
            continue

        refs   = COCONUT_REF[dataset]
        curves = res["curves"]
        e_curve = curves.get("E")

        fig, ax = plt.subplots(figsize=(8, 5))

        if e_curve and e_curve["x"]:
            ax.plot(e_curve["x"], [v * 100 for v in e_curve["acc"]],
                    label="LIMINAL (condition E — learned)",
                    color="#4CAF50", lw=2.5, marker="*", markersize=8)

        # Draw Coconut reference lines
        ref_styles = [
            ("coconut", "#F44336", "--", "Coconut (Hao et al., 2024)"),
            ("cot",     "#2196F3", ":",  "Standard CoT"),
            ("icot",    "#FF9800", "-.", "iCoT (Deng et al.)"),
        ]
        for key, color, ls, lbl in ref_styles:
            if key in refs:
                ax.axhline(refs[key], color=color, linestyle=ls, lw=1.5,
                           label=f"{lbl} ({refs[key]:.1f}%)", alpha=0.8)

        ax.set_xlabel("Hop / Proof Depth (k)", fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title(f"LIMINAL vs. Coconut — {dataset.upper()}", fontsize=12)
        ax.legend(fontsize=9, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)

        plt.tight_layout()
        fname = out_dir / f"{dataset}_vs_coconut.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"  Saved: {fname}")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot diagnostic curves from benchmark ablation results."
    )
    parser.add_argument(
        "--results", nargs="+", required=True,
        help="Path(s) to ablation JSON files produced by run_eval_benchmarks.py."
    )
    parser.add_argument(
        "--out", default="results/eval_plots",
        help="Output directory for PNG figures."
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_list = [_load_results(Path(p)) for p in args.results]
    print(f"\nPlotting {len(results_list)} result file(s) → {out_dir}\n")

    plot_accuracy_vs_hop(results_list, out_dir)
    plot_summary_bars(results_list, out_dir)
    plot_coconut_comparison(results_list, out_dir)

    print("\nAll plots saved.")


if __name__ == "__main__":
    main()

