"""Empirical Challenger Non-Regression Verification Suite for Milestone 3 (Approach C).

Adversarially tests and verifies:
1. Strict Checkpoint Loading (strict=True, zero missing or unexpected keys for best.pt & last.pt).
2. Backward Compatibility (strict=True loading for iteration 1 & iteration 2 checkpoints).
3. Milestone 1 Non-Regression (slot cosine similarity strictly < 0.50 on iteration 3 best.pt).
4. Milestone 2 Non-Regression (workspace corruption flip rate strictly > 10.0% on iteration 3 best.pt).
5. Milestone 3 Target & Comparative Analysis:
   - Mean write gate value in [0.10, 0.40].
   - Write gate active commitment vs Iteration 2 collapse (0.0000 vs 0.2500).
   - Written external memory records and their causal impact on readout and predictions.
"""

from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.models.encoder import Encoder
from src.utils.checkpoint import load_checkpoint
from src.utils.config import ModelConfig, ExternalConfig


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
    return model, vocab, cfg, epoch, metrics


class TestMilestone3NonRegressionChallenger:
    """Rigorous empirical non-regression verification for Milestone 3."""

    def test_strict_checkpoint_loading_best_pt(self):
        """Verify results/iteration_3/best.pt loads cleanly with strict=True."""
        model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_3_DIR, "best.pt")
        assert model is not None
        assert epoch >= 0
        assert "val_accuracy" in metrics or "loss" in metrics or "accuracy" in metrics

    def test_strict_checkpoint_loading_last_pt(self):
        """Verify results/iteration_3/last.pt loads cleanly with strict=True."""
        model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_3_DIR, "last.pt")
        assert model is not None
        assert epoch >= 0

    def test_backward_compatibility_iteration_1(self):
        """Verify results/iteration_1/best.pt loads cleanly with strict=True."""
        assert ITERATION_1_DIR.exists()
        model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_1_DIR, "best.pt")
        assert model is not None

    def test_backward_compatibility_iteration_2(self):
        """Verify results/iteration_2/best.pt loads cleanly with strict=True."""
        assert ITERATION_2_DIR.exists()
        model, vocab, cfg, epoch, metrics = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        assert model is not None

    def test_m1_slot_cosine_preservation(self):
        """Milestone 1 Non-Regression: verify inter-slot cosine similarity < 0.50."""
        model, vocab, cfg, _, _ = load_model_and_vocab(ITERATION_3_DIR, "best.pt")
        model.eval()

        adapter = ProntoQAAdapter()
        records = adapter.load_prosqa_from_json(TEST_DATA_PATH)[:100]
        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        N = cfg["model"]["latent_slots"]
        inter_slot_cos_list = []

        with torch.no_grad():
            for batch in dataloader:
                facts = batch["facts"]
                fact_mask = batch["fact_mask"]
                V_0, slot_mask = model.encoder(facts, fact_mask, return_slot_mask=True)
                V_0_norm = F.normalize(V_0, p=2, dim=-1)

                slot_sim = torch.einsum("bnd,bmd->bnm", V_0_norm, V_0_norm)
                eye = torch.eye(N, device=V_0.device).bool().unsqueeze(0)
                valid_pairs = (slot_mask.unsqueeze(1) * slot_mask.unsqueeze(2)).bool() & (~eye)

                if valid_pairs.any():
                    active_cosines = slot_sim[valid_pairs]
                    inter_slot_cos_list.extend(active_cosines.tolist())

        mean_cos = sum(inter_slot_cos_list) / len(inter_slot_cos_list)
        print(f"\nEmpirical Inter-Slot Cosine Similarity: {mean_cos:.4f}")
        assert mean_cos < 0.50, f"M1 regression: inter-slot cosine {mean_cos:.4f} >= 0.50"
        assert mean_cos == pytest.approx(0.1415, abs=0.01)

    def test_m2_causal_workspace_intervention_flip_rate(self):
        """Milestone 2 Non-Regression: verify workspace noise flip rate > 10.0%."""
        model, vocab, cfg, _, _ = load_model_and_vocab(ITERATION_3_DIR, "best.pt")
        model.eval()

        adapter = ProntoQAAdapter()
        records = adapter.load_prosqa_from_json(TEST_DATA_PATH)[:200]
        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        clean_preds = []
        noise_preds = []
        readout = model.workspace.readout

        with torch.no_grad():
            for batch in dataloader:
                facts = batch["facts"]
                fact_mask = batch["fact_mask"]

                # Clean forward
                clean_logits, _ = model(facts, fact_mask)
                clean_preds.extend(clean_logits.argmax(dim=-1).tolist())

                # Intervened forward (noise on readout workspace records)
                def readout_pre_hook(module, args, kwargs):
                    rec = kwargs.get("workspace_records", None) if "workspace_records" in kwargs else (args[2] if len(args) > 2 else None)
                    mask = kwargs.get("workspace_mask", None) if "workspace_mask" in kwargs else (args[3] if len(args) > 3 else None)
                    if rec is None or mask is None:
                        return args, kwargs
                    rec_mod = torch.randn_like(rec)
                    mask_mod = torch.ones_like(mask)
                    if "workspace_records" in kwargs:
                        return args, dict(kwargs, workspace_records=rec_mod, workspace_mask=mask_mod)
                    else:
                        new_args = list(args)
                        if len(new_args) > 2:
                            new_args[2] = rec_mod
                        if len(new_args) > 3:
                            new_args[3] = mask_mod
                        return tuple(new_args), kwargs

                handle = readout.register_forward_pre_hook(readout_pre_hook, with_kwargs=True)
                noise_logits, _ = model(facts, fact_mask)
                handle.remove()
                noise_preds.extend(noise_logits.argmax(dim=-1).tolist())

        flips = sum(1 for c, n in zip(clean_preds, noise_preds) if c != n)
        flip_rate = flips / len(clean_preds)
        print(f"\nEmpirical Noise Flip Rate: {flip_rate*100:.2f}% ({flips}/{len(clean_preds)})")
        assert flip_rate > 0.10, f"M2 regression: workspace noise flip rate {flip_rate*100:.2f}% <= 10.0%"

    def test_write_gate_active_range_and_comparative_dynamics(self):
        """Milestone 3 Target & Comparative Analysis across Iterations:
        - Iteration 2 collapsed to 0.0000.
        - Iteration 3 stabilized in [0.10, 0.40] (specifically 0.2500).
        """
        model2, vocab2, cfg2, _, _ = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        model3, vocab3, cfg3, _, _ = load_model_and_vocab(ITERATION_3_DIR, "best.pt")
        model2.eval()
        model3.eval()

        adapter = ProntoQAAdapter()
        records = adapter.load_prosqa_from_json(TEST_DATA_PATH)[:100]

        # Iteration 2
        dl2 = DataLoader(ReasoningDataset(records, vocab2), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
        gates2 = []
        with torch.no_grad():
            for batch in dl2:
                _, info = model2(batch["facts"], batch["fact_mask"])
                if "write_gate" in info and info["write_gate"] is not None:
                    gates2.append(info["write_gate"])
        mean_g2 = torch.cat(gates2, dim=0).mean().item() if gates2 else 0.0
        assert mean_g2 == pytest.approx(0.0000, abs=1e-5), f"Expected Iteration 2 collapse to 0.0, got {mean_g2}"

        # Iteration 3
        dl3 = DataLoader(ReasoningDataset(records, vocab3), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
        gates3 = []
        active_recs_count = []
        with torch.no_grad():
            for batch in dl3:
                _, info = model3(batch["facts"], batch["fact_mask"])
                if "write_gate" in info and info["write_gate"] is not None:
                    gates3.append(info["write_gate"])
                ws = info.get("workspace")
                if ws is not None:
                    active_recs_count.extend(ws.mask.sum(dim=-1).float().tolist())

        mean_g3 = torch.cat(gates3, dim=0).mean().item()
        avg_active_recs = sum(active_recs_count) / len(active_recs_count)

        print(f"\nIteration 2 Mean Write Gate: {mean_g2:.6f}")
        print(f"Iteration 3 Mean Write Gate: {mean_g3:.6f}")
        print(f"Iteration 3 Avg Active Records per sample: {avg_active_recs:.2f} / 16")

        assert 0.10 <= mean_g3 <= 0.40, f"Iteration 3 write gate {mean_g3:.4f} outside [0.10, 0.40]"
        assert mean_g3 == pytest.approx(0.2500, abs=0.01)
        assert avg_active_recs == pytest.approx(8.0, abs=0.01)
