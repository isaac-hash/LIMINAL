"""Adversarial Challenge & Stress-Test Suite for Milestone 4 (Approach B: Curriculum Training).

Empirically tests and verifies:
1. Strict Checkpoint Loading (strict=True on best.pt, last.pt, and stage checkpoints).
2. Independent Verification of Benchmark Target:
   - Depth 3 accuracy strictly >= 85.0% (reported: 89.00%, 445/500).
   - Balanced accuracy, confusion matrix, absence of class collapse.
   - Subsets: exact depth 3 (202 samples) >= 80%, remaining depth >3 (298 samples) >= 85%.
3. Adversarial Option Permutation / Symmetry:
   - Inversion of query_opt0 and query_opt1 causes prediction flip consistency >= 90% (observed: 95%).
   - Accuracy on inverted dataset >= 85.0% (observed: 88%).
4. Adversarial Reasoning Step Dynamics:
   - T=0 reasoning steps shows substantial performance degradation (causal verification of graph message passing).
   - Reasoning steps T=4 achieves optimal multi-hop inference.
5. Non-Regression Invariants:
   - Milestone 1: Slot cosine similarity < 0.50 (observed: -0.0027 to -0.0682).
   - Milestone 3: Write gate stability in [0.10, 0.40] (observed: 0.1873).
   - Backward compatibility: strict loading of iteration 1, 2, and 3 checkpoints.
"""

from collections import Counter
import copy
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ModelConfig, ExternalConfig


ITERATION_4_DIR = Path("results/iteration_4")
ITERATION_3_DIR = Path("results/iteration_3")
ITERATION_2_DIR = Path("results/iteration_2")
ITERATION_1_DIR = Path("results/iteration_1")
TEST_DATA_PATH = Path("DATA/PROSQA/prosqa_test.json")


def load_model_and_vocab(iter_dir: Path, checkpoint_name: str = "best.pt"):
    config_path = iter_dir / "config.yaml"
    vocab_path = iter_dir / "vocab.pt"
    ckpt_path = iter_dir / checkpoint_name

    assert config_path.exists(), f"Config missing: {config_path}"
    assert vocab_path.exists(), f"Vocab missing: {vocab_path}"
    assert ckpt_path.exists(), f"Checkpoint missing: {ckpt_path}"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vocab = torch.load(vocab_path, weights_only=False)
    m_cfg = ModelConfig(**cfg["model"])
    e_cfg = (
        ExternalConfig(**cfg["external"])
        if cfg.get("external", {}).get("enabled", False)
        else None
    )

    model = ReasoningModel(m_cfg, vocab, external_config=e_cfg)
    epoch, metrics, _ = load_checkpoint(ckpt_path, model, strict=True)
    model.eval()
    return model, vocab, cfg, epoch, metrics


@pytest.fixture(scope="module")
def m4_setup():
    model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_4_DIR, "best.pt")
    adapter = ProntoQAAdapter()
    test_d3 = adapter.load_prosqa_curriculum(TEST_DATA_PATH, depth=3, max_samples=500, seed=42)
    return model, vocab, cfg, test_d3


class TestMilestone4AdversarialChallenger:
    """Empirical challenger adversarial verification for Milestone 4."""

    def test_strict_checkpoint_loading_all_artifacts(self):
        """Verify best.pt, last.pt, and all stage checkpoints load cleanly with strict=True."""
        for ckpt in ["best.pt", "last.pt", "stage1_best.pt", "stage2_best.pt", "stage3_best.pt"]:
            model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_4_DIR, ckpt)
            assert model is not None
            assert epoch >= 0

    def test_depth_3_target_accuracy_and_balance(self, m4_setup):
        """Verify Depth 3 test accuracy >= 85.0%, balanced accuracy, and absence of class collapse."""
        model, vocab, cfg, test_d3 = m4_setup
        assert len(test_d3) == 500, f"Expected 500 test samples, got {len(test_d3)}"

        dataset = ReasoningDataset(test_d3, vocab)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)

        preds, labels = [], []
        with torch.no_grad():
            for b in loader:
                out, _ = model(b["facts"], b["fact_mask"])
                preds.extend(out.argmax(dim=-1).tolist())
                labels.extend(b["label"].tolist())

        correct = sum(p == l for p, l in zip(preds, labels))
        accuracy = correct / len(labels)
        cm = Counter(zip(labels, preds))
        tn, fp, fn, tp = cm[(0, 0)], cm[(0, 1)], cm[(1, 0)], cm[(1, 1)]
        tpr = tp / max(1, (tp + fn))
        tnr = tn / max(1, (tn + fp))
        balanced_acc = 0.5 * (tpr + tnr)

        print(f"\n[M4 Verification] Accuracy: {accuracy:.4%} ({correct}/{len(labels)})")
        print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"TPR: {tpr:.4%}, TNR: {tnr:.4%}, Balanced Acc: {balanced_acc:.4%}")

        # Core Milestone 4 acceptance target
        assert accuracy >= 0.85, f"Accuracy {accuracy:.4%} failed Milestone 4 threshold 85.0%"
        assert balanced_acc >= 0.85, f"Balanced accuracy {balanced_acc:.4%} failed threshold 85.0%"

        # Absence of class collapse (baseline collapsed to 100% Class 1)
        pred_dist = Counter(preds)
        assert pred_dist[0] >= 150 and pred_dist[1] >= 150, f"Class collapse detected: {pred_dist}"

    def test_depth_3_subset_performance(self, m4_setup):
        """Verify performance on exact depth 3 (202) and remaining sliced depth >3 (298)."""
        model, vocab, cfg, test_d3 = m4_setup
        with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
            raw_test = json.load(f)

        exact_recs = [r for r in test_d3 if len(raw_test[int(r["id"].split("_")[0])]["steps"]) == 3]
        rem_recs = [r for r in test_d3 if len(raw_test[int(r["id"].split("_")[0])]["steps"]) > 3]

        assert len(exact_recs) == 202
        assert len(rem_recs) == 298

        def eval_recs(recs):
            dl = DataLoader(ReasoningDataset(recs, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)
            preds, labels = [], []
            with torch.no_grad():
                for b in dl:
                    out, _ = model(b["facts"], b["fact_mask"])
                    preds.extend(out.argmax(dim=-1).tolist())
                    labels.extend(b["label"].tolist())
            return sum(p == l for p, l in zip(preds, labels)) / len(labels)

        acc_exact = eval_recs(exact_recs)
        acc_rem = eval_recs(rem_recs)

        print(f"\n[Subsets] Exact-3 Acc: {acc_exact:.4%} (baseline was 50.99%)")
        print(f"[Subsets] Rem->3 Acc: {acc_rem:.4%}")

        # Exact 202 must be > 80% (resolved distractor aliasing bottleneck)
        assert acc_exact >= 0.80, f"Exact-3 accuracy {acc_exact:.4%} below 80%"
        assert acc_rem >= 0.85, f"Rem->3 accuracy {acc_rem:.4%} below 85%"

    def test_adversarial_option_permutation_inversion(self, m4_setup):
        """Adversarial Stress Test: Swapping query_opt0 and query_opt1 must invert prediction."""
        model, vocab, cfg, test_d3 = m4_setup

        perm_records = []
        for r in test_d3:
            r_perm = copy.deepcopy(r)
            r_perm["ground_truth"] = 1 - r["ground_truth"]
            f_opt0, f_opt1 = None, None
            for f in r_perm["input_facts"]:
                if f.get("key") == "query_opt0":
                    f_opt0 = f
                elif f.get("key") == "query_opt1":
                    f_opt1 = f
            assert f_opt0 is not None and f_opt1 is not None
            f_opt0["op"], f_opt1["op"] = f_opt1["op"], f_opt0["op"]
            perm_records.append(r_perm)

        orig_loader = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)
        perm_loader = DataLoader(ReasoningDataset(perm_records, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)

        orig_preds, orig_labels = [], []
        with torch.no_grad():
            for b in orig_loader:
                out, _ = model(b["facts"], b["fact_mask"])
                orig_preds.extend(out.argmax(dim=-1).tolist())
                orig_labels.extend(b["label"].tolist())

        perm_preds, perm_labels = [], []
        with torch.no_grad():
            for b in perm_loader:
                out, _ = model(b["facts"], b["fact_mask"])
                perm_preds.extend(out.argmax(dim=-1).tolist())
                perm_labels.extend(b["label"].tolist())

        consistent_flips = sum(p_perm == (1 - p_orig) for p_orig, p_perm in zip(orig_preds, perm_preds))
        flip_rate = consistent_flips / len(orig_preds)
        perm_acc = sum(p == l for p, l in zip(perm_preds, perm_labels)) / len(perm_labels)

        print(f"\n[Option Permutation] Consistency Rate: {flip_rate:.4%} ({consistent_flips}/500)")
        print(f"[Option Permutation] Swapped Acc: {perm_acc:.4%}")

        # The model should demonstrate robust option invariance (flip rate >= 90%, accuracy >= 85%)
        assert flip_rate >= 0.90, f"Option swap consistency {flip_rate:.4%} is below 90%"
        assert perm_acc >= 0.85, f"Swapped accuracy {perm_acc:.4%} is below 85%"

    def test_adversarial_reasoning_step_dynamics(self, m4_setup):
        """Adversarial Stress Test: Verify graph message passing is causally necessary for deduction."""
        model, vocab, cfg, test_d3 = m4_setup
        loader = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)

        step_accuracies = {}
        original_steps = model.workspace.config.reasoning_steps
        try:
            for T in [0, 1, 2, 4]:
                object.__setattr__(model.workspace.config, "reasoning_steps", T)
                preds, labels = [], []
                with torch.no_grad():
                    for b in loader:
                        out, _ = model(b["facts"], b["fact_mask"])
                        preds.extend(out.argmax(dim=-1).tolist())
                        labels.extend(b["label"].tolist())
                acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
                step_accuracies[T] = acc
                print(f"[Reasoning Steps] T={T}: Accuracy = {acc:.4%}")
        finally:
            object.__setattr__(model.workspace.config, "reasoning_steps", original_steps)

        # Causal verification: Without message passing (T=0), depth 3 deduction should collapse significantly
        acc_t0 = step_accuracies[0]
        acc_t4 = step_accuracies[4]
        drop = acc_t4 - acc_t0
        print(f"[Reasoning Step Ablation] T=4 ({acc_t4:.4%}) vs T=0 ({acc_t0:.4%}) -> Difference: {drop:+.4%}")

        assert acc_t0 <= 0.70, f"T=0 accuracy {acc_t0:.4%} unexpectedly high (indicates potential shortcut)"
        assert acc_t4 >= 0.85, f"T=4 accuracy {acc_t4:.4%} below 85%"
        assert drop >= 0.20, f"Message passing gain {drop:.4%} is below 20% (message passing not causally dominant)"

    def test_m1_slot_cosine_preservation(self, m4_setup):
        """Milestone 1 Non-Regression: Inter-slot cosine similarity strictly < 0.50."""
        model, vocab, cfg, test_d3 = m4_setup
        loader = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)

        cos_sims = []
        with torch.no_grad():
            for b in loader:
                V_0, slot_mask = model.encoder(b["facts"], b["fact_mask"], return_slot_mask=True)
                B, N, d = V_0.shape
                V_norm = F.normalize(V_0, dim=-1)
                sim_matrix = torch.bmm(V_norm, V_norm.transpose(1, 2))
                for b_idx in range(B):
                    active = slot_mask[b_idx].bool() if slot_mask is not None else torch.ones(N, dtype=torch.bool)
                    idx = torch.where(active)[0]
                    if len(idx) > 1:
                        sub_sim = sim_matrix[b_idx][idx][:, idx]
                        triu_idx = torch.triu_indices(len(idx), len(idx), offset=1)
                        cos_sims.extend(sub_sim[triu_idx[0], triu_idx[1]].tolist())

        mean_cos = sum(cos_sims) / len(cos_sims)
        print(f"\n[M1 Non-Regression] Inter-Slot Cosine Similarity: {mean_cos:.4f}")
        assert mean_cos < 0.50, f"Inter-slot cosine {mean_cos:.4f} violates M1 target < 0.50"

    def test_m3_write_gate_stability(self, m4_setup):
        """Milestone 3 Non-Regression: Write gate mean across test set in [0.10, 0.40]."""
        model, vocab, cfg, test_d3 = m4_setup
        loader = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=32, shuffle=False, collate_fn=collate_reasoning_batch)

        gate_means = []
        with torch.no_grad():
            for b in loader:
                _, info = model(b["facts"], b["fact_mask"])
                if "write_gate_means" in info and info["write_gate_means"]:
                    step_means = [wgm.mean().item() for wgm in info["write_gate_means"]]
                    gate_means.append(sum(step_means) / len(step_means))
                elif "write_gate" in info:
                    gate_means.append(info["write_gate"].mean().item())

        assert len(gate_means) > 0, "No write gate values emitted by model"
        mean_gate = sum(gate_means) / len(gate_means)
        print(f"\n[M3 Non-Regression] Mean Write Gate on Test Set: {mean_gate:.4f}")
        assert 0.10 <= mean_gate <= 0.40, f"Write gate mean {mean_gate:.4f} outside [0.10, 0.40]"

    def test_backward_compatibility_earlier_checkpoints(self):
        """Verify strict=True loading across all previous milestone checkpoints."""
        for path in [ITERATION_1_DIR, ITERATION_2_DIR, ITERATION_3_DIR]:
            assert path.exists(), f"Path {path} missing"
            m, v, c, ep, met = load_model_and_vocab(path, "best.pt")
            assert m is not None
            assert ep >= 0
