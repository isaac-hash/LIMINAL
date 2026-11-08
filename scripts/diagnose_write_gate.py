"""Diagnostic Script for Iteration 3: Anchored Write Gate Evaluation.

Measures write gate behavior of LearnedWriteController across reasoning steps:
  1. Mean write gate across batches and steps: g_bar
  2. Write gate distribution:
     - min, max, std
     - fraction in [0.0, 0.1)  (collapsed closed / inactive)
     - fraction in [0.1, 0.4]  (target anchored regime)
     - fraction in (0.4, 1.0]  (over-active / unconstrained)
  3. Per-step write gate progression (t = 0, 1, ..., T-1)
  4. Continuous gate probability distribution (sigmoid / Gumbel limit)
  5. Pass/fail check against acceptance criterion: g_bar in [0.10, 0.40]

Usage:
    python scripts/diagnose_write_gate.py \\
        --checkpoint results/iteration_2 \\
        --data_dir DATA/PROSQA \\
        --split test \\
        --max_samples 500 \\
        --out results/iteration_3/diagnostic_before.json
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ModelConfig, ExternalConfig
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel


def evaluate_write_gates(
    model: ReasoningModel,
    dataloader: DataLoader,
    device: str = "cpu",
    target_min: float = 0.10,
    target_max: float = 0.40,
) -> dict[str, Any]:
    """Evaluate write gate statistics across the dataloader."""
    model.eval()

    # Track hard gates and raw logits per step
    # Hook into gate_net to obtain continuous logits
    collected_logits: list[torch.Tensor] = []
    write_ctrl = getattr(getattr(model, "workspace", None), "write_controller", None)
    gate_net = getattr(write_ctrl, "gate_net", None)

    hook_handle = None
    if gate_net is not None:
        def logit_hook(module, args, output):
            # output is [B, N, 1]
            collected_logits.append(output.squeeze(-1).detach().cpu())
        hook_handle = gate_net.register_forward_hook(logit_hook)

    all_hard_trajectories: list[torch.Tensor] = []  # will store [B, T, N] tensors
    all_targets: list[int] = []
    all_preds: list[int] = []

    try:
        with torch.no_grad():
            for batch in dataloader:
                facts = batch["facts"].to(device)
                fact_mask = batch["fact_mask"].to(device)
                labels = batch["label"].to(device)

                logits, info = model(facts, fact_mask)
                preds = logits.argmax(dim=-1)

                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(labels.cpu().tolist())

                traj = info.get("write_gate_trajectory", [])
                if traj and all(isinstance(t, torch.Tensor) for t in traj):
                    # stacked: [B, T, N]
                    stacked = torch.stack([t.cpu() for t in traj], dim=1)
                    all_hard_trajectories.append(stacked)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    if not all_hard_trajectories:
        raise RuntimeError("No write gate trajectory found in model info output.")

    # hard_gates: [Total_B, T, N]
    hard_gates = torch.cat(all_hard_trajectories, dim=0).float()
    B_total, T, N = hard_gates.shape
    total_evals = hard_gates.numel()

    # Hard gate statistics
    mean_hard = hard_gates.mean().item()
    std_hard = hard_gates.std().item()
    min_hard = hard_gates.min().item()
    max_hard = hard_gates.max().item()

    # Per-step statistics
    per_step_means = {}
    for t in range(T):
        per_step_means[f"step_{t}"] = hard_gates[:, t, :].mean().item()

    # Distribution buckets
    flat_hard = hard_gates.flatten()
    count_low = int((flat_hard < target_min).sum().item())
    count_target = int(((flat_hard >= target_min) & (flat_hard <= target_max)).sum().item())
    count_high = int((flat_hard > target_max).sum().item())

    frac_low = count_low / total_evals
    frac_target = count_target / total_evals
    frac_high = count_high / total_evals

    # Accuracy
    correct = sum(1 for p, y in zip(all_preds, all_targets) if p == y)
    accuracy = correct / len(all_targets) if all_targets else 0.0

    # Continuous logits and probabilities
    continuous_metrics = {}
    if collected_logits:
        # collected_logits is list of [B, N] per reasoning step
        all_logits = torch.cat(collected_logits, dim=0).flatten().float()
        mean_logit = all_logits.mean().item()
        min_logit = all_logits.min().item()
        max_logit = all_logits.max().item()
        std_logit = all_logits.std().item()

        # 2-class softmax limit: sigmoid(2 * logit)
        gumbel_probs = torch.sigmoid(2.0 * all_logits)
        mean_gumbel_prob = gumbel_probs.mean().item()
        std_gumbel_prob = gumbel_probs.std().item()

        # Standard sigmoid probability: sigmoid(logit)
        sigmoid_probs = torch.sigmoid(all_logits)
        mean_sigmoid_prob = sigmoid_probs.mean().item()
        std_sigmoid_prob = sigmoid_probs.std().item()

        continuous_metrics = {
            "mean_logit": mean_logit,
            "min_logit": min_logit,
            "max_logit": max_logit,
            "std_logit": std_logit,
            "mean_gumbel_prob": mean_gumbel_prob,
            "std_gumbel_prob": std_gumbel_prob,
            "mean_sigmoid_prob": mean_sigmoid_prob,
            "std_sigmoid_prob": std_sigmoid_prob,
            "fraction_gumbel_prob_in_target": float(
                ((gumbel_probs >= target_min) & (gumbel_probs <= target_max)).float().mean().item()
            ),
        }

    # Pass/fail criterion
    target_passed = bool(target_min <= mean_hard <= target_max)

    return {
        "accuracy": accuracy,
        "samples_evaluated": B_total,
        "num_reasoning_steps": T,
        "num_latent_slots": N,
        "total_gate_evaluations": total_evals,
        "target_passed": target_passed,
        "pass_criteria": {
            "target_metric": f"{target_min:.2f} <= mean_write_gate <= {target_max:.2f}",
            "mean_write_gate": mean_hard,
            "target_min": target_min,
            "target_max": target_max,
            "passed": target_passed,
        },
        "metrics": {
            "mean_write_gate": mean_hard,
            "std_write_gate": std_hard,
            "min_write_gate": min_hard,
            "max_write_gate": max_hard,
            "mean_slots_written_per_step": mean_hard * N,
        },
        "distribution": {
            "fraction_low_0_to_01": frac_low,
            "fraction_target_01_to_04": frac_target,
            "fraction_high_04_to_10": frac_high,
            "count_low_0_to_01": count_low,
            "count_target_01_to_04": count_target,
            "count_high_04_to_10": count_high,
        },
        "per_step_mean": per_step_means,
        "continuous_prob_metrics": continuous_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate write gate diagnostics")
    parser.add_argument("--checkpoint", default="results/iteration_2", help="Checkpoint directory")
    parser.add_argument("--data_dir", default="DATA/PROSQA", help="Path to ProsQA data")
    parser.add_argument("--split", default="test", help="Data split (test, valid, train)")
    parser.add_argument("--max_samples", type=int, default=500, help="Max test samples to evaluate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (<= 16 for CPU)")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--target_min", type=float, default=0.10, help="Minimum target write gate")
    parser.add_argument("--target_max", type=float, default=0.40, help="Maximum target write gate")
    parser.add_argument("--out", default=None, help="Output JSON path for diagnostic metrics")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint)
    vocab_path = ckpt_dir / "vocab.pt"
    vocab = torch.load(vocab_path, weights_only=False)

    config_path = ckpt_dir / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    model_cfg = ModelConfig(**cfg_dict["model"])
    ext_dict = cfg_dict.get("external", None)
    ext_cfg = ExternalConfig(**ext_dict) if ext_dict is not None else None

    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg if (ext_cfg and ext_cfg.enabled) else None,
    ).to(args.device)

    load_checkpoint(ckpt_dir, model, strict=False)

    adapter = ProntoQAAdapter()
    split_file = Path(args.data_dir) / f"prosqa_{args.split}.json"
    if not split_file.exists():
        split_file = Path(args.data_dir) / "prosqa_test.json"

    records = adapter.load_prosqa_from_json(split_file)
    if args.max_samples and len(records) > args.max_samples:
        records = records[:args.max_samples]

    dataset = ReasoningDataset(records, vocab)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_reasoning_batch,
    )

    print("=" * 72)
    print("  TEST 3: WRITE GATE DIAGNOSTICS & ACCEPTANCE CHECK")
    print(f"  Checkpoint:   {ckpt_dir} (N={model_cfg.latent_slots}, T={model_cfg.reasoning_steps})")
    print(f"  Dataset:      {split_file} ({len(records)} samples)")
    print(f"  Target Range: [{args.target_min:.2f}, {args.target_max:.2f}]")
    print("=" * 72)

    diag = evaluate_write_gates(
        model=model,
        dataloader=dataloader,
        device=args.device,
        target_min=args.target_min,
        target_max=args.target_max,
    )

    diag["checkpoint"] = str(ckpt_dir)
    diag["timestamp"] = datetime.now(timezone.utc).isoformat()
    diag["target_min"] = args.target_min
    diag["target_max"] = args.target_max

    print(f"\nWrite Gate Summary:")
    print(f"  * Mean Write Gate (g_bar):         {diag['metrics']['mean_write_gate']:.6f}")
    print(f"  * Mean Slots Written Per Step:     {diag['metrics']['mean_slots_written_per_step']:.4f} / {diag['num_latent_slots']}")
    print(f"  * Std Dev of Write Gate:           {diag['metrics']['std_write_gate']:.6f}")
    print(f"  * Min / Max Write Gate:            {diag['metrics']['min_write_gate']:.4f} / {diag['metrics']['max_write_gate']:.4f}")
    print(f"  * Task Prediction Accuracy:        {diag['accuracy'] * 100:.2f}%")

    print(f"\nDistribution Breakdown ({diag['total_gate_evaluations']} gate evaluations):")
    print(f"  * Inactive / Low  [0.0, {args.target_min:.1f}):  {diag['distribution']['fraction_low_0_to_01'] * 100:6.2f}% ({diag['distribution']['count_low_0_to_01']} slots)")
    print(f"  * Target Regime   [{args.target_min:.1f}, {args.target_max:.1f}]:  {diag['distribution']['fraction_target_01_to_04'] * 100:6.2f}% ({diag['distribution']['count_target_01_to_04']} slots)")
    print(f"  * High / Saturate ({args.target_max:.1f}, 1.0]:  {diag['distribution']['fraction_high_04_to_10'] * 100:6.2f}% ({diag['distribution']['count_high_04_to_10']} slots)")

    print(f"\nPer-Step Write Gate Progression:")
    for step_k, step_val in diag["per_step_mean"].items():
        print(f"  * {step_k}: {step_val:.6f}")

    if diag.get("continuous_prob_metrics"):
        c = diag["continuous_prob_metrics"]
        print(f"\nContinuous Probability Metrics:")
        print(f"  * Mean Gate Logit:                 {c['mean_logit']:.4f} (std: {c['std_logit']:.4f})")
        print(f"  * Mean Gumbel Probability:         {c['mean_gumbel_prob']:.6f} (std: {c['std_gumbel_prob']:.6f})")
        print(f"  * Mean Sigmoid Probability:        {c['mean_sigmoid_prob']:.6f} (std: {c['std_sigmoid_prob']:.6f})")

    status_str = "PASSED" if diag["target_passed"] else "FAILED"
    print("=" * 72)
    print(f"Target Check: Mean write gate in [{args.target_min:.2f}, {args.target_max:.2f}] -> {status_str}")
    print("=" * 72)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2)
        print(f"\nWrote diagnostic report to: {out_path}")

    return diag


if __name__ == "__main__":
    main()
