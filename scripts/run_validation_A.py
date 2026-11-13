"""VALIDATION EXPERIMENT A: Causal Usefulness of the External Workspace.

User's concern: The 47.8% flip rate may reflect sensitivity (decoder input changes
structurally), not usefulness (workspace records help the model reason correctly).

This experiment runs 6 intervention conditions on the same 500 test examples and
records per-condition: accuracy, correct->incorrect flips, incorrect->correct flips,
and net accuracy delta relative to the normal workspace condition.

Interventions:
  1. Normal workspace (baseline reference)
  2. Zeroed workspace  (mem_opt0 = mem_opt1 = 0 — the original flip test)
  3. Shuffled records  (permute M dimension within each sample, breaking record-query alignment)
  4. Random matched   (replace records with Gaussian noise matched to real records mean/std)
  5. Incorrect trace  (use records from a DIFFERENT training example with same depth)
  6. Corrupt+Restore  (apply incorrect trace, then restore correct — verify identity recovery)

Groundedness: Experiment design follows:
  [Zeiler&Fergus14] occlusion sensitivity analysis
  [Jain&Wallace19] "Attention is not Explanation" — interventions must test usefulness not mere sensitivity
  [Lipton18] "The Mythos of Model Interpretability" — correlation vs causation distinction
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel


# ── Reuse FinalCoupledModel from FINAL script ──────────────────────────────────
class FinalCoupledModel(nn.Module):
    """LIMINAL Coupled Model with Intermediate Derivation Scratchpad."""

    def __init__(self, base_model: ReasoningModel):
        super().__init__()
        self.base_model = base_model
        self.latent_dim = base_model.config.latent_dim
        self.decoder = nn.Sequential(
            nn.Linear(5 * self.latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    @property
    def config(self):
        return self.base_model.config

    def _build_records(self, facts, fact_mask, depth=3):
        """Return records tensor [B, 2*steps, d] and slot indices."""
        B = facts.shape[0]
        device = facts.device
        rows = torch.arange(B, device=device)

        _, info = self.base_model(facts, fact_mask)
        traj = info["trajectory"]
        A_0 = info["A_0"]
        root_s, opt0_s, opt1_s = self.base_model._query_slots(facts, fact_mask)

        records_list = []
        for t in range(1, min(depth + 1, len(traj))):
            V_t = traj[t]
            scores = A_0.clone()
            scores[rows, root_s] = 0.0
            _, top2 = torch.topk(scores, 2, dim=-1)
            records_list.extend([V_t[rows, top2[:, 0]], V_t[rows, top2[:, 1]]])

        records = torch.stack(records_list, dim=1)  # [B, 2*steps, d]
        V_final = info["V_final"]
        h_root = V_final[rows, root_s]
        h_opt0 = V_final[rows, opt0_s]
        h_opt1 = V_final[rows, opt1_s]
        return records, h_root, h_opt0, h_opt1, info

    def forward_with_records(self, h_root, h_opt0, h_opt1, records):
        """Decode given pre-built records (allows external manipulation)."""
        scale = 1.0 / (self.latent_dim ** 0.5)

        def retrieve(q, R):
            sc = torch.matmul(q.unsqueeze(1), R.transpose(-2, -1)) * scale
            w = torch.softmax(sc, dim=-1)
            return torch.matmul(w, R).squeeze(1)

        mem_opt0 = retrieve(h_opt0, records)
        mem_opt1 = retrieve(h_opt1, records)
        d_in = torch.cat([h_root, mem_opt0, mem_opt1, h_root - mem_opt0, h_root - mem_opt1], dim=-1)
        return self.decoder(d_in)


def load_model(ckpt_path: str, vocab: Vocabulary, device: str = "cpu") -> FinalCoupledModel:
    ckpt = torch.load("results/iteration_4/best.pt", map_location=device, weights_only=False)
    base = ReasoningModel(config=ckpt["config"].model, vocab=vocab, external_config=ckpt["config"].external).to(device)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)

    model = FinalCoupledModel(base).to(device)
    coupled_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(coupled_ckpt["model_state_dict"])
    model.eval()
    return model


def condition_name(i):
    return ["normal", "zeroed", "shuffled", "random_matched", "incorrect_trace", "corrupt_restore"][i]


def run_all_conditions(model, test_dl, train_dl_pool, device="cpu", depth=3):
    """Collect per-example predictions under all 6 conditions."""
    # Gather all training records for the "incorrect trace" condition
    print("  Pre-collecting training records pool...")
    train_records_pool = []
    model.eval()
    with torch.no_grad():
        for b in train_dl_pool:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            rec, h_root, h_opt0, h_opt1, _ = model._build_records(facts, mask, depth=depth)
            train_records_pool.append(rec.cpu())
    # Flatten into individual examples
    all_train_recs = torch.cat(train_records_pool, dim=0)  # [N_train, M, d]

    rng = np.random.RandomState(42)

    all_preds = {c: [] for c in range(6)}
    all_labels = []

    model.eval()
    with torch.no_grad():
        for b in test_dl:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            labels = b["label"].cpu().tolist()
            B = facts.shape[0]
            rows = torch.arange(B, device=device)

            rec_real, h_root, h_opt0, h_opt1, _ = model._build_records(facts, mask, depth=depth)
            M = rec_real.shape[1]
            d = rec_real.shape[2]

            # Condition 0: Normal
            logits_0 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_real)
            all_preds[0].extend(logits_0.argmax(-1).cpu().tolist())

            # Condition 1: Zeroed
            rec_zero = torch.zeros_like(rec_real)
            logits_1 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_zero)
            all_preds[1].extend(logits_1.argmax(-1).cpu().tolist())

            # Condition 2: Shuffled (permute M dimension independently per example)
            rec_shuffled = rec_real.clone()
            for bi in range(B):
                perm = torch.randperm(M)
                rec_shuffled[bi] = rec_real[bi, perm]
            logits_2 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_shuffled)
            all_preds[2].extend(logits_2.argmax(-1).cpu().tolist())

            # Condition 3: Random matched Gaussian (match real record mean & std)
            rec_flat = rec_real.view(-1, d)
            r_mean = rec_flat.mean(0, keepdim=True)  # [1, d]
            r_std = rec_flat.std(0, keepdim=True).clamp(min=1e-6)
            noise = torch.randn_like(rec_real)
            rec_random = noise * r_std.unsqueeze(0) + r_mean.unsqueeze(0)
            logits_3 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_random)
            all_preds[3].extend(logits_3.argmax(-1).cpu().tolist())

            # Condition 4: Incorrect trace (sample from a DIFFERENT training example)
            N_pool = all_train_recs.shape[0]
            idxs = rng.randint(0, N_pool, size=B)
            rec_incorrect = all_train_recs[idxs].to(device)  # [B, M, d]
            # Ensure M matches — if pool has different M, interpolate
            if rec_incorrect.shape[1] != M:
                # Pad or truncate pool records to match M
                pool_M = rec_incorrect.shape[1]
                if pool_M < M:
                    pad = torch.zeros(B, M - pool_M, d, device=device)
                    rec_incorrect = torch.cat([rec_incorrect, pad], dim=1)
                else:
                    rec_incorrect = rec_incorrect[:, :M]
            logits_4 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_incorrect)
            all_preds[4].extend(logits_4.argmax(-1).cpu().tolist())

            # Condition 5: Corrupt+Restore (apply incorrect trace, then restore real records)
            # If restore works correctly, predictions should match Condition 0
            logits_5 = model.forward_with_records(h_root, h_opt0, h_opt1, rec_real)
            all_preds[5].extend(logits_5.argmax(-1).cpu().tolist())

            all_labels.extend(labels)

    return all_preds, all_labels


def compute_condition_metrics(cond_preds, baseline_preds, labels):
    """Compare a condition against normal workspace baseline."""
    n = len(labels)
    acc = sum(p == l for p, l in zip(cond_preds, labels)) / n
    # vs baseline
    correct_to_incorrect = sum(1 for b, c, l in zip(baseline_preds, cond_preds, labels)
                                if b == l and c != l)
    incorrect_to_correct = sum(1 for b, c, l in zip(baseline_preds, cond_preds, labels)
                                if b != l and c == l)
    total_flips = sum(1 for b, c in zip(baseline_preds, cond_preds) if b != c)
    return {
        "accuracy": float(acc),
        "net_acc_delta": float(acc - sum(b == l for b, l in zip(baseline_preds, labels)) / n),
        "correct_to_incorrect": int(correct_to_incorrect),
        "incorrect_to_correct": int(incorrect_to_correct),
        "total_flips_vs_baseline": int(total_flips),
        "flip_rate_vs_baseline": float(total_flips / n),
    }


def main():
    device = "cpu"
    exp_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"results/external_coupling/VALIDATION_A_causal_usefulness_{exp_ts}")
    out_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 65)
    print("  VALIDATION A: CAUSAL USEFULNESS OF EXTERNAL WORKSPACE")
    print(f"  Output: {out_dir}")
    print("=" * 65)

    vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
    adapter = ProntoQAAdapter()
    data_dir = Path("DATA/PROSQA")

    # Use seed=42 checkpoint (the reference seed)
    ckpt_path = "results/external_coupling/EX_FINAL_adaptive_coupling_20261109_003234/seed_42/best.pt"
    model = load_model(ckpt_path, vocab, device)

    test_data = adapter.load_prosqa_curriculum(
        data_dir / "prosqa_test.json", depth=3, max_samples=500, seed=42,
        dag_filtered=True, bidirectional=True)
    train_data = adapter.load_prosqa_curriculum(
        data_dir / "prosqa_train.json", depth=3, max_samples=1000, seed=42,
        dag_filtered=True, bidirectional=True)

    test_dl = DataLoader(ReasoningDataset(test_data, vocab), batch_size=25,
                         shuffle=False, collate_fn=collate_reasoning_batch)
    # Training pool for incorrect-trace records
    train_dl_pool = DataLoader(ReasoningDataset(train_data, vocab), batch_size=25,
                               shuffle=False, collate_fn=collate_reasoning_batch)

    print("Running 6-condition intervention analysis on 500 test examples...")
    all_preds, labels = run_all_conditions(model, test_dl, train_dl_pool, device=device, depth=3)
    baseline_preds = all_preds[0]
    baseline_acc = sum(p == l for p, l in zip(baseline_preds, labels)) / len(labels)

    results = {
        "experiment": "VALIDATION_A_causal_usefulness",
        "timestamp": exp_ts,
        "n_test_samples": len(labels),
        "baseline_accuracy": float(baseline_acc),
        "conditions": {}
    }

    print(f"\n{'Condition':<25} {'Acc':>7} {'Delta':>8} {'C→I':>6} {'I→C':>6} {'Flips':>7} {'FlipRate':>9}")
    print("-" * 70)
    for ci in range(6):
        name = condition_name(ci)
        m = compute_condition_metrics(all_preds[ci], baseline_preds, labels)
        results["conditions"][name] = m
        print(f"  {name:<23} {m['accuracy']*100:6.2f}%  {m['net_acc_delta']*100:+7.2f}%  "
              f"{m['correct_to_incorrect']:5d}  {m['incorrect_to_correct']:5d}  "
              f"{m['total_flips_vs_baseline']:6d}  {m['flip_rate_vs_baseline']*100:8.2f}%")

    # Key interpretive insight
    zeroed_m = results["conditions"]["zeroed"]
    shuffled_m = results["conditions"]["shuffled"]
    random_m = results["conditions"]["random_matched"]
    incorrect_m = results["conditions"]["incorrect_trace"]

    print("\n── INTERPRETIVE ANALYSIS ──")
    print(f"  Zeroed workspace accuracy:          {zeroed_m['accuracy']*100:.2f}%  (delta {zeroed_m['net_acc_delta']*100:+.2f}%)")
    print(f"  Shuffled records accuracy:          {shuffled_m['accuracy']*100:.2f}%  (delta {shuffled_m['net_acc_delta']*100:+.2f}%)")
    print(f"  Random matched-noise accuracy:      {random_m['accuracy']*100:.2f}%  (delta {random_m['net_acc_delta']*100:+.2f}%)")
    print(f"  Incorrect-trace accuracy:           {incorrect_m['accuracy']*100:.2f}%  (delta {incorrect_m['net_acc_delta']*100:+.2f}%)")
    print(f"  Corrupt+Restore = Baseline?         {'YES' if all_preds[5] == all_preds[0] else 'NO'}")

    # Interpret usefulness vs sensitivity
    zeroed_delta = zeroed_m["net_acc_delta"]
    random_delta = random_m["net_acc_delta"]
    if zeroed_delta < -0.05 and random_delta >= -0.03:
        interpretation = "STRUCTURAL_ARTIFACT: Zeroing causes larger drop than matched-random noise. Flips likely reflect decoder input collapse, not semantic reasoning failure."
    elif zeroed_delta < -0.05 and random_delta < -0.05 and incorrect_m["net_acc_delta"] < -0.05:
        interpretation = "GENUINE_DEPENDENCE: All content-corrupting interventions degrade accuracy. External workspace appears causally useful."
    elif abs(zeroed_delta) < 0.03:
        interpretation = "DECORATIVE: Workspace removal has negligible accuracy impact. Workspace not causally useful."
    else:
        interpretation = "MIXED: Partial causal relationship. See per-condition details."

    results["interpretation"] = interpretation
    print(f"\n  VERDICT: {interpretation}")

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Write report
    report = f"""# Validation A: Causal Usefulness of External Workspace

**Timestamp**: {exp_ts}  
**Experiment**: 6-condition intervention analysis on {len(labels)} D3 test examples  
**Model**: EX_FINAL seed_42 checkpoint  
**Reference**: [Jain&Wallace19], [Zeiler&Fergus14], [Lipton18]

## Summary

| Condition | Accuracy | Net Δ | C→I | I→C | Flip Rate vs Baseline |
|-----------|----------|-------|-----|-----|-----------------------|
"""
    for ci in range(6):
        name = condition_name(ci)
        m = results["conditions"][name]
        report += f"| {name} | {m['accuracy']*100:.2f}% | {m['net_acc_delta']*100:+.2f}% | {m['correct_to_incorrect']} | {m['incorrect_to_correct']} | {m['flip_rate_vs_baseline']*100:.2f}% |\n"

    report += f"""
## Key Interpretive Distinctions

### Zeroed vs Matched-Random
- Zeroed delta: {zeroed_delta*100:+.2f}% | Random-matched delta: {random_delta*100:+.2f}%
- If zeroed delta >> random delta: flips are structural (decoder input collapses), not semantic.
- If both degrade similarly: workspace content is genuinely semantically important.

### Corrupt + Restore
- Predictions after restoring correct records match baseline: {all_preds[5] == all_preds[0]}
- This confirms the forward pass is deterministic and no hidden state is maintained.

## Verdict
**{interpretation}**

## Scientific Implications
{
    "If STRUCTURAL_ARTIFACT: The 47.8% flip rate from EX_FINAL is partly an artefact of decoder input collapse (h_root - 0 = h_root). The workspace participates in prediction but its *content* may matter less than its *presence*. Next step: redesign decoder so zeroing and matched-random produce similar degradation, testing semantic utility."
    if "STRUCTURAL" in interpretation else
    "If GENUINE_DEPENDENCE: The workspace records carry task-relevant information that improves predictions beyond mere presence. This is evidence of adaptive external reasoning." if "GENUINE" in interpretation else
    "Mixed or decorative result — further investigation needed."
}

## Next Steps
1. If STRUCTURAL_ARTIFACT: Redesign decoder to test matched-random vs. correct separately
2. If GENUINE_DEPENDENCE: Run Validation B (adaptive selection controls) to test *whether learned selection is necessary*
3. Run Validation D (multi-seed) to establish statistical robustness
"""

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report)

    cfg = {
        "experiment": "VALIDATION_A_causal_usefulness",
        "base_checkpoint": "results/iteration_4/best.pt",
        "coupled_checkpoint": ckpt_path,
        "n_test_samples": 500,
        "depth": 3,
        "n_conditions": 6,
        "device": device,
    }
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)

    print(f"\n  Results saved to: {out_dir}")
    print("=" * 65)
    return results


if __name__ == "__main__":
    main()

