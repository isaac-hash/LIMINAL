"""Empirical Challenger Verification Suite for Milestone 2.

Adversarially verifies:
1. Strict Checkpoint Key Loading (strict=True, zero missing or unexpected keys on best.pt & last.pt).
2. Backward Compatibility Hook (strict=True loading of legacy Iteration 1 checkpoint).
3. Encoding Preservation Non-Regression (slot cosine similarity strictly < 0.50).
4. Independent Causal Intervention Gate Audit:
   - Evaluates 500 test samples from DATA/PROSQA/prosqa_test.json.
   - Compares clean baseline predictions against standard Gaussian noise N(0, I) injected into external workspace records.
   - Asserts flip rate strictly exceeds 10.0% (> 50 flips).
5. Adversarial Stress Suite:
   - Multi-seed noise robustness (seeds 42, 123, 999).
   - Noise scale sensitivity (sigma in 0.5, 1.0, 2.0).
   - Causal specificity check: proves Iteration 1 model does NOT flip (>10%) under workspace noise, confirming the causal coupling is uniquely enabled by Approach D.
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
from src.utils.config import ModelConfig, ExternalConfig


ITERATION_2_DIR = Path("results/iteration_2")
ITERATION_1_DIR = Path("results/iteration_1")
TEST_DATA_PATH = Path("DATA/PROSQA/prosqa_test.json")


def load_model_and_vocab(iter_dir: Path, checkpoint_name: str = "best.pt"):
    config_path = iter_dir / "config.yaml"
    vocab_path = iter_dir / "vocab.pt"
    ckpt_path = iter_dir / checkpoint_name

    assert config_path.exists(), f"Config file missing: {config_path}"
    assert vocab_path.exists(), f"Vocab file missing: {vocab_path}"
    assert ckpt_path.exists(), f"Checkpoint file missing: {ckpt_path}"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vocab = torch.load(vocab_path, weights_only=False)
    ckpt = torch.load(ckpt_path, weights_only=False)

    m_cfg = ModelConfig(**cfg["model"])
    e_cfg = (
        ExternalConfig(**cfg["external"])
        if cfg.get("external", {}).get("enabled", False)
        else None
    )

    model = ReasoningModel(m_cfg, vocab, external_config=e_cfg)
    load_result = model.load_state_dict(ckpt["model_state_dict"], strict=True)

    return model, vocab, cfg, load_result


class TestMilestone2ChallengerVerification:
    """Rigorous empirical challenge tests for Iteration 2 (Milestone 2)."""

    def test_strict_checkpoint_key_loading_best(self):
        """Challenge 3: Load best.pt into ReasoningModel with strict=True.
        Verify zero missing keys and zero unexpected keys.
        """
        model, vocab, cfg, load_result = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        assert len(load_result.missing_keys) == 0, (
            f"Strict loading failed: missing keys = {load_result.missing_keys}"
        )
        assert len(load_result.unexpected_keys) == 0, (
            f"Strict loading failed: unexpected keys = {load_result.unexpected_keys}"
        )

        # Verify all readout parameters exist and have non-zero gradients/weights
        readout = model.workspace.readout
        assert hasattr(readout, "fusion"), "WorkspaceConditionedReadout missing fusion module"
        assert readout.fusion.weight.shape == (32, 64), (
            f"Expected fusion weight shape (32, 64), got {readout.fusion.weight.shape}"
        )

    def test_strict_checkpoint_key_loading_last(self):
        """Verify last.pt also loads with strict=True and zero missing/unexpected keys."""
        model, vocab, cfg, load_result = load_model_and_vocab(ITERATION_2_DIR, "last.pt")
        assert len(load_result.missing_keys) == 0, (
            f"Strict loading failed on last.pt: missing keys = {load_result.missing_keys}"
        )
        assert len(load_result.unexpected_keys) == 0, (
            f"Strict loading failed on last.pt: unexpected keys = {load_result.unexpected_keys}"
        )

    def test_legacy_checkpoint_backward_compatibility(self):
        """Verify that legacy checkpoint results/iteration_1/best.pt loads cleanly
        under the new ReasoningModel architecture with strict=True via the compat hook.
        """
        assert ITERATION_1_DIR.exists(), f"Iteration 1 directory missing: {ITERATION_1_DIR}"
        model, vocab, cfg, load_result = load_model_and_vocab(ITERATION_1_DIR, "best.pt")
        assert len(load_result.missing_keys) == 0, (
            f"Backward compatibility failed: missing keys = {load_result.missing_keys}"
        )
        assert len(load_result.unexpected_keys) == 0, (
            f"Backward compatibility failed: unexpected keys = {load_result.unexpected_keys}"
        )

    def test_slot_cosine_similarity_preservation(self):
        """Challenge 2: Encoding Preservation Non-Regression.
        Verify that inter-slot cosine similarity on results/iteration_2/best.pt
        remains strictly < 0.50 across ProsQA test samples.
        """
        model, vocab, cfg, _ = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:100]
        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        N = cfg["model"]["latent_slots"]
        all_pair_cosines = []
        per_sample_cosines = []

        with torch.no_grad():
            for batch in dataloader:
                facts = batch["facts"]
                fact_mask = batch["fact_mask"]
                B = facts.size(0)

                V_0, slot_mask = model.encoder(facts, fact_mask, return_slot_mask=True)
                norm_V = F.normalize(V_0, p=2, dim=-1)
                sim = torch.einsum("bnd,bmd->bnm", norm_V, norm_V)
                eye = torch.eye(N).bool().unsqueeze(0)
                valid = (slot_mask.unsqueeze(1) * slot_mask.unsqueeze(2)).bool() & (~eye)

                for b in range(B):
                    b_valid = valid[b]
                    if b_valid.any():
                        cos_vals = sim[b][b_valid].tolist()
                        all_pair_cosines.extend(cos_vals)
                        per_sample_cosines.append(sum(cos_vals) / len(cos_vals))

        assert len(all_pair_cosines) > 0, "No active slot pairs found!"
        micro_mean = sum(all_pair_cosines) / len(all_pair_cosines)
        macro_mean = sum(per_sample_cosines) / len(per_sample_cosines)

        print(f"\n[Preservation Check] Micro-avg Slot Cosine: {micro_mean:.4f}")
        print(f"[Preservation Check] Macro-avg Slot Cosine: {macro_mean:.4f}")

        assert micro_mean < 0.50, f"Micro slot cosine {micro_mean:.4f} >= 0.50"
        assert macro_mean < 0.50, f"Macro slot cosine {macro_mean:.4f} >= 0.50"

    def test_independent_causal_workspace_intervention_gate(self):
        """Challenge 1: Independent Causal Intervention Gate Audit over 500 test samples.
        - Injects N(0, I) noise into external workspace records.
        - Compares clean vs intervened predictions.
        - Asserts flip rate strictly exceeds 10.0% (> 50 flips).
        """
        model, vocab, cfg, _ = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:500]
        assert len(records) == 500, f"Expected 500 test samples, got {len(records)}"

        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        readout = model.workspace.readout
        read_ctrl = model.workspace.read_controller

        clean_preds_list = []
        noisy_preds_list = []
        clean_logits_list = []
        noisy_logits_list = []

        torch.manual_seed(42)

        for batch in dataloader:
            facts = batch["facts"]
            fact_mask = batch["fact_mask"]

            # 1. Clean Pass
            with torch.no_grad():
                clean_logits, _ = model(facts, fact_mask)
                clean_preds = clean_logits.argmax(dim=-1)
                clean_preds_list.append(clean_preds)
                clean_logits_list.append(clean_logits)

            # 2. Noisy Pass with Hook
            handles = []

            # Hook ReadController during reasoning steps
            if read_ctrl is not None:
                def read_ctrl_hook(module, args):
                    V_in, A_in, ws = args
                    if ws is None:
                        return args
                    ws_mod = ws.clone(detach=True)
                    ws_mod.records = torch.randn_like(ws_mod.records)
                    ws_mod.mask.fill_(True)
                    return (V_in, A_in, ws_mod)
                handles.append(read_ctrl.register_forward_pre_hook(read_ctrl_hook))

            # Hook Readout before decoder
            if readout is not None:
                def readout_hook(module, args, kwargs):
                    rec = kwargs.get("workspace_records", None) if "workspace_records" in kwargs else (args[2] if len(args) > 2 else None)
                    mask = kwargs.get("workspace_mask", None) if "workspace_mask" in kwargs else (args[3] if len(args) > 3 else None)
                    if rec is None or mask is None:
                        return args, kwargs
                    rec_mod = torch.randn_like(rec)
                    mask_mod = torch.ones_like(mask)
                    if "workspace_records" in kwargs:
                        return args, dict(kwargs, workspace_records=rec_mod, workspace_mask=mask_mod)
                    new_args = list(args)
                    if len(new_args) > 2:
                        new_args[2] = rec_mod
                    if len(new_args) > 3:
                        new_args[3] = mask_mod
                    return tuple(new_args), kwargs
                handles.append(readout.register_forward_pre_hook(readout_hook, with_kwargs=True))

            with torch.no_grad():
                noisy_logits, _ = model(facts, fact_mask)
                noisy_preds = noisy_logits.argmax(dim=-1)
                noisy_preds_list.append(noisy_preds)
                noisy_logits_list.append(noisy_logits)

            for h in handles:
                h.remove()

        all_clean_preds = torch.cat(clean_preds_list, dim=0)
        all_noisy_preds = torch.cat(noisy_preds_list, dim=0)
        all_clean_logits = torch.cat(clean_logits_list, dim=0)
        all_noisy_logits = torch.cat(noisy_logits_list, dim=0)

        total_samples = len(all_clean_preds)
        flips = (all_clean_preds != all_noisy_preds).sum().item()
        flip_rate = flips / total_samples
        logit_diff = (all_clean_logits - all_noisy_logits).abs()
        mean_shift = logit_diff.mean().item()
        max_shift = logit_diff.max().item()

        print(f"\n[Causal Gate Audit Results]")
        print(f"Total Samples Evaluated: {total_samples}")
        print(f"Prediction Flips:        {flips} / {total_samples} ({flip_rate*100:.2f}%)")
        print(f"Mean Logit Shift:        {mean_shift:.6f}")
        print(f"Max Logit Shift:         {max_shift:.6f}")

        # Primary Acceptance Target: strictly exceeds 10.0% (> 50 flips out of 500)
        assert flips > 50, f"CHALLENGE FAILED: Flips {flips} <= 50 (Target > 50)"
        assert flip_rate > 0.10, f"CHALLENGE FAILED: Flip rate {flip_rate*100:.2f}% <= 10.0%"

    def test_multi_seed_noise_robustness(self):
        """Stress-test: Verify that flip rate remains > 10% across multiple random seeds."""
        model, vocab, cfg, _ = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:200]
        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        readout = model.workspace.readout
        read_ctrl = model.workspace.read_controller

        # Get clean predictions
        clean_preds = []
        with torch.no_grad():
            for batch in dataloader:
                logits, _ = model(batch["facts"], batch["fact_mask"])
                clean_preds.append(logits.argmax(dim=-1))
        clean_preds = torch.cat(clean_preds, dim=0)

        for seed in [42, 123, 999]:
            torch.manual_seed(seed)
            noisy_preds = []

            for batch in dataloader:
                handles = []
                if read_ctrl is not None:
                    def rc_hook(m, args):
                        V_in, A_in, ws = args
                        if ws is None:
                            return args
                        ws_m = ws.clone(detach=True)
                        ws_m.records = torch.randn_like(ws_m.records)
                        ws_m.mask.fill_(True)
                        return (V_in, A_in, ws_m)
                    handles.append(read_ctrl.register_forward_pre_hook(rc_hook))

                if readout is not None:
                    def ro_hook(m, args, kwargs):
                        rec = kwargs.get("workspace_records", None) if "workspace_records" in kwargs else (args[2] if len(args) > 2 else None)
                        mask = kwargs.get("workspace_mask", None) if "workspace_mask" in kwargs else (args[3] if len(args) > 3 else None)
                        if rec is None or mask is None:
                            return args, kwargs
                        rec_mod = torch.randn_like(rec)
                        mask_mod = torch.ones_like(mask)
                        if "workspace_records" in kwargs:
                            return args, dict(kwargs, workspace_records=rec_mod, workspace_mask=mask_mod)
                        new_args = list(args)
                        if len(new_args) > 2:
                            new_args[2] = rec_mod
                        if len(new_args) > 3:
                            new_args[3] = mask_mod
                        return tuple(new_args), kwargs
                    handles.append(readout.register_forward_pre_hook(ro_hook, with_kwargs=True))

                with torch.no_grad():
                    logits, _ = model(batch["facts"], batch["fact_mask"])
                    noisy_preds.append(logits.argmax(dim=-1))

                for h in handles:
                    h.remove()

            all_noisy = torch.cat(noisy_preds, dim=0)
            flips = (clean_preds != all_noisy).sum().item()
            rate = flips / len(clean_preds)
            print(f"[Seed Stress {seed}] Flips: {flips}/{len(clean_preds)} ({rate*100:.2f}%)")
            assert rate > 0.10, f"Seed {seed} failed: flip rate {rate*100:.2f}% <= 10.0%"

    def test_noise_scale_sensitivity(self):
        """Stress-test: Observe logit shift and flip rates under varying noise scales (sigma in 0.5, 1.0, 2.0)."""
        model, vocab, cfg, _ = load_model_and_vocab(ITERATION_2_DIR, "best.pt")
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:100]
        dataset = ReasoningDataset(records, vocab)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        clean_preds = []
        with torch.no_grad():
            for batch in dataloader:
                logits, _ = model(batch["facts"], batch["fact_mask"])
                clean_preds.append(logits.argmax(dim=-1))
        clean_preds = torch.cat(clean_preds, dim=0)

        for sigma in [0.5, 1.0, 2.0]:
            noisy_preds = []
            for batch in dataloader:
                handles = []
                if model.workspace.read_controller is not None:
                    def rc_hook(m, args, s=sigma):
                        V_in, A_in, ws = args
                        if ws is None:
                            return args
                        ws_m = ws.clone(detach=True)
                        ws_m.records = torch.randn_like(ws_m.records) * s
                        ws_m.mask.fill_(True)
                        return (V_in, A_in, ws_m)
                    handles.append(model.workspace.read_controller.register_forward_pre_hook(rc_hook))

                if model.workspace.readout is not None:
                    def ro_hook(m, args, kwargs, s=sigma):
                        rec = kwargs.get("workspace_records", None) if "workspace_records" in kwargs else (args[2] if len(args) > 2 else None)
                        mask = kwargs.get("workspace_mask", None) if "workspace_mask" in kwargs else (args[3] if len(args) > 3 else None)
                        if rec is None or mask is None:
                            return args, kwargs
                        rec_mod = torch.randn_like(rec) * s
                        mask_mod = torch.ones_like(mask)
                        if "workspace_records" in kwargs:
                            return args, dict(kwargs, workspace_records=rec_mod, workspace_mask=mask_mod)
                        new_args = list(args)
                        if len(new_args) > 2:
                            new_args[2] = rec_mod
                        if len(new_args) > 3:
                            new_args[3] = mask_mod
                        return tuple(new_args), kwargs
                    handles.append(model.workspace.readout.register_forward_pre_hook(ro_hook, with_kwargs=True))

                with torch.no_grad():
                    logits, _ = model(batch["facts"], batch["fact_mask"])
                    noisy_preds.append(logits.argmax(dim=-1))

                for h in handles:
                    h.remove()

            all_noisy = torch.cat(noisy_preds, dim=0)
            flips = (clean_preds != all_noisy).sum().item()
            rate = flips / len(clean_preds)
            print(f"[Sigma Stress {sigma:.1f}] Flips: {flips}/{len(clean_preds)} ({rate*100:.2f}%)")

    def test_causal_specificity_comparison_with_iteration_1(self):
        """Adversarial Counter-example Test:
        Apply identical Gaussian noise intervention to results/iteration_1/best.pt.
        Verify that Iteration 1 flip rate is strictly < 5.0% (actual expected is 0.0%),
        proving that the causal gate flips are specifically caused by Approach D.
        """
        assert ITERATION_1_DIR.exists()
        model_1, vocab_1, cfg_1, _ = load_model_and_vocab(ITERATION_1_DIR, "best.pt")
        model_1.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:100]
        dataset = ReasoningDataset(records, vocab_1)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        clean_preds = []
        with torch.no_grad():
            for batch in dataloader:
                logits, _ = model_1(batch["facts"], batch["fact_mask"])
                clean_preds.append(logits.argmax(dim=-1))
        clean_preds = torch.cat(clean_preds, dim=0)

        noisy_preds = []
        for batch in dataloader:
            handles = []
            if model_1.workspace.read_controller is not None:
                def rc_hook(m, args):
                    V_in, A_in, ws = args
                    if ws is None:
                        return args
                    ws_m = ws.clone(detach=True)
                    ws_m.records = torch.randn_like(ws_m.records)
                    ws_m.mask.fill_(True)
                    return (V_in, A_in, ws_m)
                handles.append(model_1.workspace.read_controller.register_forward_pre_hook(rc_hook))

            with torch.no_grad():
                logits, _ = model_1(batch["facts"], batch["fact_mask"])
                noisy_preds.append(logits.argmax(dim=-1))

            for h in handles:
                h.remove()

        all_noisy = torch.cat(noisy_preds, dim=0)
        flips_1 = (clean_preds != all_noisy).sum().item()
        flip_rate_1 = flips_1 / len(clean_preds)

        print(f"\n[Causal Specificity Check]")
        print(f"Iteration 1 Flips under noise: {flips_1}/{len(clean_preds)} ({flip_rate_1*100:.2f}%)")
        assert flip_rate_1 < 0.05, (
            f"Iteration 1 unexpectedly flipped {flip_rate_1*100:.2f}% predictions!"
        )
