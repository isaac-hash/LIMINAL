"""Adversarial Stress Test Suite for Milestone 1 (Approach A: Entity-Factored Encoder).

Adversarial Challenger Suite:
1. Permutation Invariance Test:
   - Facts represent an unordered multiset.
   - 10 randomized permutations of input facts per sample.
   - Verify slot states V_0 and slot masks A_0 are bit-identical within floating point tolerance (max |Delta| < 1e-5).
   - Verify relation edge generator E_0 is permutation invariant.
2. Empty Slot Masking & Gradient Audit:
   - Adversarial input containing facts for only 1 entity (7 of 8 slots completely empty).
   - Inactive slots have V_0[s] == 0.0 and A_0[s] == 0.0.
   - Active slot is non-zero with A_0 == 1.0.
   - Backward pass propagates non-zero gradients into encoder parameters without NaNs or Infs.
3. Extreme Edge Cases:
   - 0-fact fully masked sample.
   - Heterogeneous batch with varying slot occupancy (1 slot, 2 slots, 8 slots).
   - End-to-end ReasoningModel gradient audit under 1-entity starvation.
"""

import pytest
import torch
import torch.nn.functional as F

from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.encoder import Encoder
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig


def create_mock_vocab() -> Vocabulary:
    vocab = Vocabulary()
    vocab.fact_types["relation"] = len(vocab.fact_types)
    vocab.fact_types["attribute"] = len(vocab.fact_types)
    for i in range(16):
        vocab.entities[f"e_{i}"] = len(vocab.entities)
        vocab.keys[f"k_{i}"] = len(vocab.keys)
    for i in range(4):
        vocab.ops[f"op_{i}"] = len(vocab.ops)
    return vocab


class TestAdversarialPermutationInvariance:
    """Stress-test permutation invariance across fact multisets."""

    @pytest.mark.parametrize("routing", ["entity", "key"])
    def test_permutation_invariance_synthetic_10_permutations(self, routing: str):
        """Generate 10 randomized permutations of valid input facts in a sample.
        Verify slot states V_0 and slot masks A_0 are bit-identical within float tolerance (< 1e-5).
        """
        torch.manual_seed(42)
        B, max_facts, num_slots, latent_dim = 2, 24, 8, 32
        encoder = Encoder(
            type_vocab_size=10,
            entity_vocab_size=30,
            key_vocab_size=30,
            op_vocab_size=10,
            embed_dim=16,
            latent_dim=latent_dim,
            num_slots=num_slots,
            routing=routing,
        )
        encoder.eval()

        # Construct synthetic facts with 18 valid facts and 6 pads per sample
        num_valid = 18
        facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
        fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

        for b in range(B):
            facts[b, :num_valid, 0] = torch.randint(1, 4, (num_valid,))
            facts[b, :num_valid, 1] = torch.randint(0, 20, (num_valid,))
            facts[b, :num_valid, 2] = torch.randint(0, 20, (num_valid,))
            facts[b, :num_valid, 3] = torch.randint(0, 5, (num_valid,))
            facts[b, :num_valid, 4] = torch.randint(0, 3, (num_valid,))
            fact_mask[b, :num_valid] = 1.0

        with torch.no_grad():
            V_0_orig, A_0_orig = encoder(facts, fact_mask, return_slot_mask=True)

        # Execute 10 randomized permutations of the valid facts
        for perm_idx in range(10):
            facts_perm = facts.clone()
            fact_mask_perm = fact_mask.clone()

            for b in range(B):
                perm = torch.randperm(num_valid)
                facts_perm[b, :num_valid] = facts[b, :num_valid][perm]
                # fact_mask remains 1.0 for the valid slice

            with torch.no_grad():
                V_0_perm, A_0_perm = encoder(facts_perm, fact_mask_perm, return_slot_mask=True)

            max_delta_V = (V_0_orig - V_0_perm).abs().max().item()
            max_delta_A = (A_0_orig - A_0_perm).abs().max().item()

            assert max_delta_V < 1e-5, (
                f"Permutation {perm_idx} violated V_0 invariance for routing='{routing}'. "
                f"max|Delta| = {max_delta_V:.2e} >= 1e-5"
            )
            assert max_delta_A == 0.0, (
                f"Permutation {perm_idx} violated A_0 invariance for routing='{routing}'. "
                f"max|Delta| = {max_delta_A}"
            )

    def test_permutation_invariance_real_prosqa_dataset(self):
        """Test permutation invariance using real ProsQA test set examples."""
        adapter = ProntoQAAdapter()
        examples = adapter.load_prosqa_from_json("DATA/PROSQA/prosqa_test.json")[:5]
        vocab = torch.load("results/iteration_1/vocab.pt", weights_only=False)
        ds = ReasoningDataset(examples, vocab)
        dl = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=collate_reasoning_batch)
        batch = next(iter(dl))

        facts = batch["facts"]
        fact_mask = batch["fact_mask"]
        B, max_facts, _ = facts.shape

        encoder = Encoder(
            type_vocab_size=len(vocab.fact_types) + 2,
            entity_vocab_size=len(vocab.entities) + 2,
            key_vocab_size=len(vocab.keys) + 2,
            op_vocab_size=len(vocab.ops) + 2,
            embed_dim=16,
            latent_dim=32,
            num_slots=8,
            routing="entity",
        )
        encoder.eval()

        with torch.no_grad():
            V_0_orig, A_0_orig = encoder(facts, fact_mask, return_slot_mask=True)

        for perm_idx in range(10):
            facts_perm = facts.clone()
            fact_mask_perm = fact_mask.clone()

            for b in range(B):
                n_valid = int(fact_mask[b].sum().item())
                if n_valid > 1:
                    p = torch.randperm(n_valid)
                    facts_perm[b, :n_valid] = facts[b, :n_valid][p]

            with torch.no_grad():
                V_0_perm, A_0_perm = encoder(facts_perm, fact_mask_perm, return_slot_mask=True)

            delta_V = (V_0_orig - V_0_perm).abs().max().item()
            delta_A = (A_0_orig - A_0_perm).abs().max().item()

            assert delta_V < 1e-5, f"Real data perm {perm_idx} failed V_0 invariance: {delta_V:.2e}"
            assert delta_A == 0.0, f"Real data perm {perm_idx} failed A_0 invariance: {delta_A}"

    def test_relation_edges_permutation_invariance(self):
        """Verify that ReasoningModel._build_relation_edges is also permutation invariant."""
        vocab = create_mock_vocab()
        config = ModelConfig(
            type="graph",
            latent_slots=8,
            latent_dim=32,
            edge_dim=4,
            encoder_routing="entity",
            relation_edges=True,
        )
        model = ReasoningModel(config, vocab)
        model.eval()

        B, max_facts = 2, 20
        facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
        fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

        rel_id = model.relation_type_id
        num_valid = 12
        for b in range(B):
            facts[b, :num_valid, 0] = rel_id
            facts[b, :num_valid, 1] = torch.randint(0, 16, (num_valid,))
            facts[b, :num_valid, 2] = torch.randint(0, 16, (num_valid,))
            facts[b, :num_valid, 3] = 1
            facts[b, :num_valid, 4] = 0
            fact_mask[b, :num_valid] = 1.0

        with torch.no_grad():
            E_0_orig = model._build_relation_edges(facts, fact_mask, torch.float32)

        for perm_idx in range(10):
            facts_perm = facts.clone()
            for b in range(B):
                p = torch.randperm(num_valid)
                facts_perm[b, :num_valid] = facts[b, :num_valid][p]

            with torch.no_grad():
                E_0_perm = model._build_relation_edges(facts_perm, fact_mask, torch.float32)

            delta_E = (E_0_orig - E_0_perm).abs().max().item()
            assert delta_E == 0.0, f"Relation edges perm {perm_idx} failed: max delta = {delta_E}"


class TestAdversarialEmptySlotMaskingAndGradientAudit:
    """Stress-test empty slot zeroing and gradient flow under extreme slot starvation."""

    @pytest.mark.parametrize("target_slot", [0, 3, 7])
    def test_single_entity_empty_slot_masking(self, target_slot: int):
        """Construct adversarial input containing facts for only 1 entity (7 of 8 slots empty).
        Verify:
        - All 7 inactive slots have V_0[s] == 0.0 and A_0[s] == 0.0.
        - The occupied slot is non-zero with A_0 == 1.0.
        """
        N = 8
        latent_dim = 32
        encoder = Encoder(
            type_vocab_size=10,
            entity_vocab_size=32,
            key_vocab_size=32,
            op_vocab_size=10,
            latent_dim=latent_dim,
            num_slots=N,
            routing="entity",
        )
        encoder.eval()

        B = 2
        num_facts = 6
        facts = torch.zeros(B, num_facts, 5, dtype=torch.long)
        fact_mask = torch.ones(B, num_facts, dtype=torch.float32)

        # All facts belong to target entity `target_slot` (since target_slot % 8 == target_slot)
        facts[..., 0] = 1
        facts[..., 1] = target_slot
        facts[..., 2] = 2
        facts[..., 3] = 1
        facts[..., 4] = 1

        V_0, A_0 = encoder(facts, fact_mask, return_slot_mask=True)

        inactive_slots = [s for s in range(N) if s != target_slot]

        # 1. Mask verification
        for s in inactive_slots:
            assert torch.all(A_0[:, s] == 0.0), f"Inactive slot {s} mask is not 0.0"
        assert torch.all(A_0[:, target_slot] == 1.0), f"Active slot {target_slot} mask is not 1.0"

        # 2. State verification
        for s in inactive_slots:
            max_val = V_0[:, s, :].abs().max().item()
            assert max_val == 0.0, f"Inactive slot {s} has non-zero values! max|V_0| = {max_val}"

        active_norm = torch.norm(V_0[:, target_slot, :], dim=-1)
        assert torch.all(active_norm > 1e-3), (
            f"Active slot {target_slot} norm collapsed to zero: {active_norm}"
        )

    def test_single_entity_gradient_audit(self):
        """Verify that backward pass propagates non-zero gradients into encoder parameters
        without producing NaNs or infs when 7 of 8 slots are starved.
        """
        torch.manual_seed(123)
        N = 8
        latent_dim = 32
        encoder = Encoder(
            type_vocab_size=10,
            entity_vocab_size=32,
            key_vocab_size=32,
            op_vocab_size=10,
            latent_dim=latent_dim,
            num_slots=N,
            routing="entity",
        )
        encoder.train()

        B = 2
        num_facts = 5
        target_entity = 5  # maps to slot 5 % 8 = 5
        facts = torch.zeros(B, num_facts, 5, dtype=torch.long)
        facts[..., 0] = 2
        facts[..., 1] = target_entity
        facts[..., 2] = 3
        facts[..., 3] = 1
        facts[..., 4] = 1
        fact_mask = torch.ones(B, num_facts, dtype=torch.float32)

        V_0, A_0 = encoder(facts, fact_mask, return_slot_mask=True)

        # Loss computed from V_0
        loss = (V_0 ** 2).sum() + A_0.sum()
        loss.backward()

        # Check gradients for all encoder parameters
        has_nonzero_grad = False
        for name, param in encoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has None grad"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} contains NaN grad"
                assert not torch.isinf(param.grad).any(), f"Parameter {name} contains Inf grad"

                grad_norm = param.grad.abs().sum().item()
                if "entity_embed" in name or "fact_mlp" in name or "type_embed" in name:
                    assert grad_norm > 0.0, f"Parameter {name} received zero gradient!"
                    has_nonzero_grad = True

        assert has_nonzero_grad, "No non-zero gradients found across active parameters"

    def test_heterogeneous_batch_isolation(self):
        """Test batch containing heterogeneous samples:
        Sample 0: 1 entity (slot 2)
        Sample 1: 2 entities (slots 1, 4)
        Sample 2: 8 entities (all slots active)
        Sample 3: 0 entities (all padding)
        Ensure slot states and masks across batch items are completely isolated without leakage.
        """
        N = 8
        latent_dim = 32
        encoder = Encoder(
            type_vocab_size=10,
            entity_vocab_size=32,
            key_vocab_size=32,
            op_vocab_size=10,
            latent_dim=latent_dim,
            num_slots=N,
            routing="entity",
        )
        encoder.eval()

        B = 4
        max_facts = 8
        facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
        fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

        # Sample 0: entity 2 only
        facts[0, :3, 1] = 2
        fact_mask[0, :3] = 1.0

        # Sample 1: entities 1 and 4
        facts[1, 0, 1] = 1
        facts[1, 1, 1] = 4
        fact_mask[1, :2] = 1.0

        # Sample 2: entities 0 through 7
        for i in range(8):
            facts[2, i, 1] = i
        fact_mask[2, :] = 1.0

        # Sample 3: all pads (fact_mask all 0.0)

        V_0, A_0 = encoder(facts, fact_mask, return_slot_mask=True)

        # Verify Sample 0: only slot 2 active
        assert A_0[0, 2] == 1.0
        assert A_0[0, [0, 1, 3, 4, 5, 6, 7]].sum() == 0.0
        assert (V_0[0, [0, 1, 3, 4, 5, 6, 7], :].abs().max() == 0.0)

        # Verify Sample 1: only slots 1 and 4 active
        assert A_0[1, 1] == 1.0 and A_0[1, 4] == 1.0
        assert A_0[1, [0, 2, 3, 5, 6, 7]].sum() == 0.0
        assert (V_0[1, [0, 2, 3, 5, 6, 7], :].abs().max() == 0.0)

        # Verify Sample 2: all 8 slots active
        assert A_0[2].sum() == 8.0
        assert (A_0[2] == 1.0).all()

        # Verify Sample 3: all 8 slots inactive and zero
        assert A_0[3].sum() == 0.0
        assert (V_0[3].abs().max() == 0.0)
        assert not torch.isnan(V_0[3]).any()

    def test_end_to_end_reasoning_model_gradient_flow_starved(self):
        """Verify end-to-end model backward pass under 1-entity starvation.
        Ensures message passing, readout, and decoder handle sparse slot graphs safely.
        """
        vocab = create_mock_vocab()
        config = ModelConfig(
            type="graph",
            latent_slots=8,
            latent_dim=32,
            edge_dim=4,
            encoder_routing="entity",
            relation_edges=True,
            reasoning_steps=2,
            num_classes=2,
        )
        model = ReasoningModel(config, vocab)
        model.train()

        B, max_facts = 2, 6
        facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
        fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

        # Only 1 entity (entity 3)
        facts[:, :4, 0] = 1
        facts[:, :4, 1] = 3
        facts[:, :4, 2] = 2
        fact_mask[:, :4] = 1.0

        logits, info = model(facts, fact_mask)
        loss = logits.sum()
        loss.backward()

        # Confirm logits are valid numbers
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

        # Confirm encoder parameters received finite, non-zero gradients
        enc_grad_sum = sum(
            p.grad.abs().sum().item()
            for p in model.encoder.parameters()
            if p.grad is not None
        )
        assert enc_grad_sum > 0.0, "Encoder received 0 gradient in end-to-end starved test"

        for name, p in model.named_parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"
                assert not torch.isinf(p.grad).any(), f"Inf grad in {name}"
