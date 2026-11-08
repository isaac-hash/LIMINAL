"""Empirical Challenger Verification Suite for Milestone 1.

Adversarially verifies:
1. Independent Standalone Slot Cosine Gate Audit (< 0.50) over 100 test samples.
2. Multi-Batch Relation Edge Adjacency Isolation (no accumulation or cross-talk across batch items).
3. Strict Checkpoint Key Loading (strict=True, zero missing or unexpected keys).
4. Batch size invariance and boundary condition robustness.
"""

from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig


ITERATION_DIR = Path("results/iteration_1")
TEST_DATA_PATH = Path("DATA/PROSQA/prosqa_test.json")


class TestMilestone1ChallengerVerification:
    """Rigorous empirical challenge tests for Iteration 1."""

    def test_strict_checkpoint_key_loading(self):
        """Challenge 3: Load best.pt into ReasoningModel with strict=True.
        Verify zero missing keys and zero unexpected keys.
        """
        assert ITERATION_DIR.exists(), f"Iteration directory not found: {ITERATION_DIR}"
        config_path = ITERATION_DIR / "config.yaml"
        vocab_path = ITERATION_DIR / "vocab.pt"
        ckpt_path = ITERATION_DIR / "best.pt"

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

        assert len(load_result.missing_keys) == 0, (
            f"Strict loading failed: missing keys = {load_result.missing_keys}"
        )
        assert len(load_result.unexpected_keys) == 0, (
            f"Strict loading failed: unexpected keys = {load_result.unexpected_keys}"
        )

    def test_multi_batch_relation_edge_adjacency_isolation_synthetic(self):
        """Challenge 2 (Part A): Multi-Batch Relation Edge Adjacency Isolation.
        Pass a synthetic batch of B=4 samples with varying numbers of relation facts:
        - Sample 0: 0 relation facts (empty graph)
        - Sample 1: 3 relation facts
        - Sample 2: 1 relation fact
        - Sample 3: 5 relation facts
        Verify that:
        - E_0 has shape [4, N, N, 1].
        - Batch item 0 has sum 0.0 (no edge leakage or accumulation from items 1, 2, 3).
        - Each batch slice E_0[b] strictly matches isolated single-item evaluation E_0_single.
        """
        vocab_path = ITERATION_DIR / "vocab.pt"
        config_path = ITERATION_DIR / "config.yaml"
        vocab = torch.load(vocab_path, weights_only=False)
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        m_cfg = ModelConfig(**cfg["model"])
        model = ReasoningModel(m_cfg, vocab)
        model.eval()

        N = m_cfg.latent_slots
        rel_type = model.relation_type_id
        assert rel_type >= 0, "Vocab does not contain 'relation' fact type"

        # Find valid entity and key tokens
        entities = list(vocab.entities.keys())
        keys = list(vocab.keys.keys())
        valid_entity_tokens = [vocab.entities[k] for k in entities[:10]]
        rel_key_tokens = [vocab.keys[k] for k in keys if k in vocab.entities]
        assert len(rel_key_tokens) >= 5, "Need at least 5 relation key tokens"

        B, max_facts = 4, 10
        facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
        fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

        attr_type = 0 if rel_type != 0 else 1

        # Sample 0: 0 relations (only 4 attributes)
        for i in range(4):
            facts[0, i] = torch.tensor([attr_type, valid_entity_tokens[i], 0, 1, 0])
            fact_mask[0, i] = 1.0

        # Sample 1: 3 relations + 1 attribute
        for i in range(3):
            facts[1, i] = torch.tensor([rel_type, valid_entity_tokens[i], rel_key_tokens[i], 1, 0])
            fact_mask[1, i] = 1.0
        facts[1, 3] = torch.tensor([attr_type, valid_entity_tokens[3], 0, 1, 0])
        fact_mask[1, 3] = 1.0

        # Sample 2: 1 relation
        facts[2, 0] = torch.tensor([rel_type, valid_entity_tokens[4], rel_key_tokens[1], 1, 0])
        fact_mask[2, 0] = 1.0

        # Sample 3: 5 relations
        for i in range(5):
            facts[3, i] = torch.tensor([
                rel_type,
                valid_entity_tokens[(i + 1) % len(valid_entity_tokens)],
                rel_key_tokens[i % len(rel_key_tokens)],
                1,
                0,
            ])
            fact_mask[3, i] = 1.0

        with torch.no_grad():
            E_0_batch = model._build_relation_edges(facts, fact_mask, torch.float32)

        assert E_0_batch.shape == (B, N, N, 1), f"Unexpected shape {E_0_batch.shape}"

        # Assert Sample 0 has ZERO relation edges (no accumulation into batch item 0)
        assert E_0_batch[0].sum().item() == 0.0, (
            f"Batch item 0 leaked edges! Sum = {E_0_batch[0].sum().item()}"
        )
        assert E_0_batch[1].sum().item() == 3.0, (
            f"Batch item 1 expected sum 3.0, got {E_0_batch[1].sum().item()}"
        )
        assert E_0_batch[2].sum().item() == 1.0, (
            f"Batch item 2 expected sum 1.0, got {E_0_batch[2].sum().item()}"
        )
        assert E_0_batch[3].sum().item() == 5.0, (
            f"Batch item 3 expected sum 5.0, got {E_0_batch[3].sum().item()}"
        )

        # Assert bit-identical match against isolated single-item evaluations
        for b in range(B):
            single_facts = facts[b:b+1]
            single_mask = fact_mask[b:b+1]
            with torch.no_grad():
                E_0_single = model._build_relation_edges(single_facts, single_mask, torch.float32)
            diff = (E_0_batch[b] - E_0_single[0]).abs().max().item()
            assert diff == 0.0, f"Batch item {b} differed from isolated single item: max diff {diff}"

    def test_multi_batch_relation_edge_adjacency_isolation_real_data(self):
        """Challenge 2 (Part B): Multi-Batch Relation Edge Adjacency Isolation on real ProsQA data."""
        vocab = torch.load(ITERATION_DIR / "vocab.pt", weights_only=False)
        with open(ITERATION_DIR / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        m_cfg = ModelConfig(**cfg["model"])
        model = ReasoningModel(m_cfg, vocab)
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:4]
        ds = ReasoningDataset(records, vocab)
        b4 = collate_reasoning_batch([ds[i] for i in range(4)])

        with torch.no_grad():
            E_0_batch = model._build_relation_edges(b4["facts"], b4["fact_mask"], torch.float32)

        for i in range(4):
            b1 = collate_reasoning_batch([ds[i]])
            with torch.no_grad():
                E_0_single = model._build_relation_edges(b1["facts"], b1["fact_mask"], torch.float32)

            diff = (E_0_batch[i] - E_0_single[0]).abs().max().item()
            assert diff == 0.0, (
                f"Real ProsQA sample {i} edge isolation failed: max diff = {diff}"
            )

    def test_standalone_slot_cosine_gate_audit(self):
        """Challenge 1: Independent Standalone Slot Cosine Gate Audit.
        - Load results/iteration_1/best.pt and results/iteration_1/vocab.pt.
        - Evaluate over 100 test samples from DATA/PROSQA/prosqa_test.json.
        - Compute pairwise off-diagonal slot cosine similarity across active slot pairs.
        - Assert that the value is strictly < 0.50.
        """
        vocab = torch.load(ITERATION_DIR / "vocab.pt", weights_only=False)
        ckpt = torch.load(ITERATION_DIR / "best.pt", weights_only=False)
        with open(ITERATION_DIR / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        m_cfg = ModelConfig(**cfg["model"])
        e_cfg = (
            ExternalConfig(**cfg["external"])
            if cfg.get("external", {}).get("enabled", False)
            else None
        )

        model = ReasoningModel(m_cfg, vocab, external_config=e_cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:100]
        assert len(records) == 100, f"Expected 100 test samples, got {len(records)}"

        ds = ReasoningDataset(records, vocab)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch
        )

        all_pair_cosines = []
        per_sample_cosines = []
        active_counts = []
        N = m_cfg.latent_slots

        with torch.no_grad():
            for batch in dl:
                facts = batch["facts"]
                fact_mask = batch["fact_mask"]
                V_0, slot_mask = model.encoder(facts, fact_mask, return_slot_mask=True)
                B = facts.shape[0]

                norm_V = F.normalize(V_0, p=2, dim=-1)
                sim = torch.einsum("bnd,bmd->bnm", norm_V, norm_V)
                eye = torch.eye(N).bool().unsqueeze(0)
                valid = (slot_mask.unsqueeze(1) * slot_mask.unsqueeze(2)).bool() & (~eye)

                for b in range(B):
                    n_act = int(slot_mask[b].sum().item())
                    active_counts.append(n_act)
                    b_valid = valid[b]
                    if b_valid.any():
                        cos_vals = sim[b][b_valid].tolist()
                        all_pair_cosines.extend(cos_vals)
                        per_sample_cosines.append(sum(cos_vals) / len(cos_vals))

        assert len(all_pair_cosines) > 0, "No active slot pairs found in evaluation!"
        micro_mean = sum(all_pair_cosines) / len(all_pair_cosines)
        macro_mean = sum(per_sample_cosines) / len(per_sample_cosines)

        print(f"\n[Challenger Audit] Micro-average Slot Cosine: {micro_mean:.4f}")
        print(f"[Challenger Audit] Macro-average Slot Cosine: {macro_mean:.4f}")
        print(f"[Challenger Audit] Evaluated Samples: {len(records)}")
        print(f"[Challenger Audit] Total Active Slot Pairs: {len(all_pair_cosines)}")
        print(f"[Challenger Audit] Active Slots / Sample: {sum(active_counts)/len(active_counts):.2f}/{N}")

        # Primary acceptance assertion: strictly < 0.50
        assert micro_mean < 0.50, (
            f"CHALLENGE FAILED: Micro-average slot cosine similarity {micro_mean:.4f} >= 0.50"
        )
        assert macro_mean < 0.50, (
            f"CHALLENGE FAILED: Macro-average slot cosine similarity {macro_mean:.4f} >= 0.50"
        )

    def test_encoder_batch_invariance(self):
        """Stress-test: Verify that Encoder output V_0 and slot_mask for a sample
        are completely invariant whether evaluated in batch size 1 or batch size 16.
        """
        vocab = torch.load(ITERATION_DIR / "vocab.pt", weights_only=False)
        ckpt = torch.load(ITERATION_DIR / "best.pt", weights_only=False)
        with open(ITERATION_DIR / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        m_cfg = ModelConfig(**cfg["model"])
        e_cfg = (
            ExternalConfig(**cfg["external"])
            if cfg.get("external", {}).get("enabled", False)
            else None
        )
        model = ReasoningModel(m_cfg, vocab, external_config=e_cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        records = ProntoQAAdapter().load_prosqa_from_json(TEST_DATA_PATH)[:16]
        ds = ReasoningDataset(records, vocab)

        b16 = collate_reasoning_batch([ds[i] for i in range(16)])
        with torch.no_grad():
            V_16, mask_16 = model.encoder(b16["facts"], b16["fact_mask"], return_slot_mask=True)

        for i in range(16):
            b1 = collate_reasoning_batch([ds[i]])
            with torch.no_grad():
                V_1, mask_1 = model.encoder(b1["facts"], b1["fact_mask"], return_slot_mask=True)

            delta_V = (V_16[i] - V_1[0]).abs().max().item()
            delta_mask = (mask_16[i] - mask_1[0]).abs().max().item()

            assert delta_V < 1e-6, f"Batch invariance violated for sample {i}: max delta {delta_V}"
            assert delta_mask == 0.0, f"Mask batch invariance violated for sample {i}"
