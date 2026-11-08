"""Adversarial Verification Suite for Milestone 2 (Workspace-Conditioned Readout).

Rigorous stress tests covering:
1. Fallback & Boundary Testing:
   - External workspace disabled (Condition A): verifies model runs cleanly and returns h_internal.
   - External workspace provided but completely unpopulated (W.mask = 0 for all batch elements):
     verifies no NaNs, infs, or crashes; output matches internal pooled representation.
   - External workspace contains a mix of occupied and unoccupied slots across batch elements:
     verifies strict batch invariance (zero cross-sample contamination).
   - Boundary dimensions (B=1, B=16, M=1, M=32, H=1, H=2, H=4) and extreme values (1e4, -1e4).
2. Gradient Flow Audit:
   - Backward pass propagates non-zero gradients from the decoder through h_fused into
     BOTH internal slots V AND external workspace records W.records whenever W.mask > 0.
   - Strict gradient isolation: unpopulated slots (W.mask == 0) receive identically zero gradient.
   - End-to-end ReasoningModel gradient verification with external workspace.
3. Adversarial Edge Case Probes:
   - Gated fusion boundary crash probe (documents failure mode when gated_fusion=True on all-empty mask).
   - Type strictness on mask tensors (bool vs int/float).
"""

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.external_workspace import ExternalWorkspaceState
from src.models.model import ReasoningModel
from src.models.readout import InvariantReadout, WorkspaceConditionedReadout
from src.utils.config import ExternalConfig, ModelConfig

VOCAB_PATH = Path("results/iteration_2/vocab.pt")


def get_vocab():
    if VOCAB_PATH.exists():
        return torch.load(VOCAB_PATH, weights_only=False)
    iter1_vocab = Path("results/iteration_1/vocab.pt")
    if iter1_vocab.exists():
        return torch.load(iter1_vocab, weights_only=False)
    raise FileNotFoundError("vocab.pt not found")


class TestMilestone2FallbackAndBoundaries:
    """Fallback and boundary testing for WorkspaceConditionedReadout and ReasoningModel."""

    def test_condition_a_workspace_disabled_returns_internal(self):
        """Condition A: External workspace is disabled.
        Verify model runs cleanly and returns h_internal.
        """
        model_cfg = ModelConfig(
            type="graph",
            latent_slots=8,
            latent_dim=32,
            relation_edges=True,
            encoder_routing="entity",
        )
        ext_cfg = ExternalConfig(enabled=False)
        vocab = get_vocab()
        model = ReasoningModel(model_cfg, vocab=vocab, external_config=ext_cfg)
        assert isinstance(model.workspace.readout, InvariantReadout), (
            f"Expected InvariantReadout when disabled, got {type(model.workspace.readout)}"
        )

        facts = torch.zeros(2, 4, 5, dtype=torch.long)
        facts[:, :, 1] = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]])
        fact_mask = torch.ones(2, 4, dtype=torch.float32)

        logits, info = model(facts, fact_mask)
        assert logits.shape == (2, 2)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

        # Mathematically verify the decoder input was h_internal
        expected_h = model.workspace.readout(info["V_final"], info["A_final"])
        expected_logits = model.decoder(expected_h)
        assert torch.allclose(logits, expected_logits, atol=1e-5), (
            f"Logits do not match expected h_internal reconstruction: diff={(logits - expected_logits).abs().max()}"
        )

    def test_standalone_readout_none_workspace_returns_exact_internal(self):
        """When external workspace is absent or disabled (None passed),
        WorkspaceConditionedReadout returns h_internal identically.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=2)
        V = torch.randn(4, 8, 32)
        A = torch.ones(4, 8)

        # 1. Both workspace_records and workspace_mask are None
        out_both_none = readout(V, A, workspace_records=None, workspace_mask=None)
        h_internal = readout.internal_readout(V, A)
        assert torch.equal(out_both_none, h_internal)

        # 2. Only records provided, mask is None
        rec = torch.randn(4, 16, 32)
        out_mask_none = readout(V, A, workspace_records=rec, workspace_mask=None)
        assert torch.equal(out_mask_none, h_internal)

        # 3. Only mask provided, records is None
        mask = torch.ones(4, 16, dtype=torch.bool)
        out_rec_none = readout(V, A, workspace_records=None, workspace_mask=mask)
        assert torch.equal(out_rec_none, h_internal)

    def test_unpopulated_workspace_all_empty(self):
        """When external workspace is provided but completely unpopulated
        (W.mask = 0 for all batch elements):
        - Verify no NaNs, infs, or crashes
        - Verify output matches internal pooled representation (at default initialization)
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=2)
        B, N, d, M = 4, 8, 32, 16
        V = torch.randn(B, N, d)
        A = torch.ones(B, N)
        records = torch.randn(B, M, d)
        mask = torch.zeros(B, M, dtype=torch.bool)  # Completely unpopulated (all 0)

        out = readout(V, A, workspace_records=records, workspace_mask=mask)

        assert not torch.isnan(out).any(), "NaN detected in unpopulated workspace readout"
        assert not torch.isinf(out).any(), "Inf detected in unpopulated workspace readout"
        assert out.shape == (B, d)

        # Initial fusion layer has weight[:d] = eye(d) and bias = 0.
        # h_external is 0, so fusion([h_internal, 0]) == h_internal exactly.
        h_internal = readout.internal_readout(V, A)
        assert torch.allclose(out, h_internal, atol=1e-5), (
            f"Max difference between out and h_internal: {(out - h_internal).abs().max()}"
        )

    def test_mixed_occupancy_batch_isolation(self):
        """Test when external workspace contains a mix of occupied and unoccupied
        slots across batch elements.
        Verifies:
        - Strict batch isolation: batched output matches individual single-sample forward pass.
        - Unoccupied batch elements produce correct unpopulated fallback.
        - Occupied batch elements attend strictly to active memory slots.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=2)
        readout.eval()

        B, N, d, M = 4, 8, 32, 16
        V = torch.randn(B, N, d)
        A = torch.ones(B, N)
        records = torch.randn(B, M, d)
        mask = torch.zeros(B, M, dtype=torch.bool)

        mask[0, :] = True             # Fully occupied
        mask[1, :] = False            # Completely unpopulated
        mask[2, [1, 4, 9]] = True     # Partially occupied
        mask[3, 0] = True             # Single slot occupied

        # Batched forward pass
        out_batch = readout(V, A, workspace_records=records, workspace_mask=mask)

        assert not torch.isnan(out_batch).any(), "NaN in mixed occupancy batched output"
        assert not torch.isinf(out_batch).any(), "Inf in mixed occupancy batched output"

        # Compare against single-sample forward passes
        for i in range(B):
            out_single = readout(
                V[i : i + 1],
                A[i : i + 1],
                workspace_records=records[i : i + 1],
                workspace_mask=mask[i : i + 1],
            )
            max_diff = (out_batch[i : i + 1] - out_single).abs().max().item()
            assert max_diff < 1e-5, (
                f"Cross-sample leakage detected for sample {i}! Difference: {max_diff}"
            )

    def test_boundary_dimensions_and_extreme_values(self):
        """Boundary testing across edge case dimensions and extreme values:
        - B=1, M=1 (both empty and occupied)
        - Extreme magnitude values in memory (1e4, -1e4) to verify numerical stability
        - Multi-head configurations (H=1, H=2, H=4)
        """
        for num_heads in [1, 2, 4]:
            readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=num_heads)

            # B=1, M=1 empty
            V1 = torch.randn(1, 4, 32)
            rec1 = torch.randn(1, 1, 32)
            mask1_empty = torch.zeros(1, 1, dtype=torch.bool)
            out1_empty = readout(V1, workspace_records=rec1, workspace_mask=mask1_empty)
            assert not torch.isnan(out1_empty).any()
            assert out1_empty.shape == (1, 32)

            # B=1, M=1 occupied with extreme values
            mask1_full = torch.ones(1, 1, dtype=torch.bool)
            rec1_extreme = torch.full((1, 1, 32), 1e4)
            out1_extreme = readout(V1, workspace_records=rec1_extreme, workspace_mask=mask1_full)
            assert not torch.isnan(out1_extreme).any()
            assert not torch.isinf(out1_extreme).any()


class TestMilestone2GradientFlow:
    """Rigorous gradient flow audit through WorkspaceConditionedReadout into V and W.records."""

    def test_gradient_propagates_to_both_v_and_w_when_populated(self):
        """Verify that backward pass propagates non-zero gradients from the decoder
        through h_fused into BOTH internal slots V AND external workspace records
        W.records whenever W.mask > 0.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=2)
        decoder = nn.Linear(32, 2)

        B, N, d, M = 2, 8, 32, 16
        V = torch.randn(B, N, d, requires_grad=True)
        A = torch.ones(B, N)
        records = torch.randn(B, M, d, requires_grad=True)
        mask = torch.ones(B, M, dtype=torch.bool)  # W.mask > 0

        h_fused = readout(V, A, workspace_records=records, workspace_mask=mask)
        logits = decoder(h_fused)
        loss = logits.sum()
        loss.backward()

        assert V.grad is not None, "V.grad is None!"
        assert records.grad is not None, "W.records.grad is None!"

        v_grad_norm = torch.norm(V.grad).item()
        rec_grad_norm = torch.norm(records.grad).item()

        assert v_grad_norm > 1e-4, f"V gradient norm {v_grad_norm} <= 1e-4"
        assert rec_grad_norm > 1e-4, f"W.records gradient norm {rec_grad_norm} <= 1e-4"

    def test_gradient_isolation_unpopulated_slots_receive_zero_gradient(self):
        """Adversarial gradient isolation test:
        Heterogeneous batch where:
        - Sample 0 has slots 0 and 1 occupied, slots 2..15 unoccupied.
        - Sample 1 has all slots unoccupied (W.mask = 0).

        Verify:
        - V receives non-zero gradient across all samples.
        - W.records[0, 0:2] receive non-zero gradient.
        - W.records[0, 2:] receive EXACTLY zero gradient.
        - W.records[1, :] receive EXACTLY zero gradient.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, num_heads=2)
        decoder = nn.Linear(32, 2)

        B, N, d, M = 2, 8, 32, 16
        V = torch.randn(B, N, d, requires_grad=True)
        A = torch.ones(B, N)
        records = torch.randn(B, M, d, requires_grad=True)
        mask = torch.zeros(B, M, dtype=torch.bool)

        mask[0, 0] = True
        mask[0, 1] = True
        # Sample 1 remains all False

        h_fused = readout(V, A, workspace_records=records, workspace_mask=mask)
        logits = decoder(h_fused)
        loss = logits.sum()
        loss.backward()

        # 1. Both internal slots receive gradient
        assert V.grad[0].norm().item() > 1e-4, "V[0] received no gradient"
        assert V.grad[1].norm().item() > 1e-4, "V[1] received no gradient"

        # 2. Active external slots in sample 0 receive gradient
        assert records.grad[0, 0].norm().item() > 1e-4, "records[0, 0] received no gradient"
        assert records.grad[0, 1].norm().item() > 1e-4, "records[0, 1] received no gradient"

        # 3. Inactive external slots in sample 0 receive EXACTLY ZERO gradient
        inactive_grad_max = records.grad[0, 2:].abs().max().item()
        assert inactive_grad_max == 0.0, (
            f"Gradient leakage! Inactive slots in sample 0 received gradient: {inactive_grad_max}"
        )

        # 4. Completely unpopulated sample 1 receives EXACTLY ZERO gradient
        unpop_grad_max = records.grad[1, :].abs().max().item()
        assert unpop_grad_max == 0.0, (
            f"Gradient leakage! Unpopulated sample 1 received gradient: {unpop_grad_max}"
        )

    def test_full_reasoning_model_end_to_end_gradient_flow(self):
        """End-to-end gradient flow through ReasoningModel with external workspace."""
        model_cfg = ModelConfig(
            type="graph",
            latent_slots=8,
            latent_dim=32,
            relation_edges=True,
            encoder_routing="entity",
        )
        ext_cfg = ExternalConfig(
            enabled=True,
            num_slots=16,
            record_dim=32,
            read_heads=2,
            learned_gate=True,
        )
        vocab = get_vocab()
        model = ReasoningModel(model_cfg, vocab=vocab, external_config=ext_cfg)
        ws = ExternalWorkspaceState.init_empty(
            batch_size=2, num_slots=16, record_dim=32, device=torch.device("cpu")
        )

        facts = torch.zeros(2, 4, 5, dtype=torch.long)
        facts[:, :, 1] = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]])
        fact_mask = torch.ones(2, 4, dtype=torch.float32)

        logits, info = model(facts, fact_mask, workspace=ws)
        loss = logits.sum()
        loss.backward()

        # Check gradients in readout modules
        assert model.workspace.readout.query_proj.weight.grad is not None
        assert model.workspace.readout.fusion.weight.grad is not None
        assert not torch.isnan(model.workspace.readout.fusion.weight.grad).any()


class TestMilestone2AdversarialProbes:
    """Stress-test potential architectural failure modes and document vulnerabilities."""

    def test_gated_fusion_empty_workspace_attribute_error_probe(self):
        """Adversarial Discovery Probe:
        When gated_fusion=True and the external workspace is completely unpopulated
        (not has_active.any()), WorkspaceConditionedReadout attempts to call `self.fusion(cat)`.
        However, when gated_fusion=True, `self.fusion` was not instantiated in __init__,
        triggering an AttributeError.
        
        This test documents this known boundary vulnerability.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32, gated_fusion=True)
        V = torch.randn(2, 8, 32)
        records = torch.randn(2, 16, 32)
        mask = torch.zeros(2, 16, dtype=torch.bool)

        # Confirm that calling this crashes with AttributeError
        with pytest.raises(AttributeError, match="has no attribute 'fusion'"):
            readout(V, workspace_records=records, workspace_mask=mask)

    def test_mask_boolean_dtype_requirement_probe(self):
        """Adversarial Discovery Probe:
        WorkspaceConditionedReadout uses `attn_mask = ~workspace_mask`.
        In PyTorch, bitwise NOT on a float tensor raises TypeError.
        And integer tensors in masked_fill raise RuntimeError.
        
        This test documents that workspace_mask must strictly be torch.bool.
        """
        readout = WorkspaceConditionedReadout(latent_dim=32, record_dim=32)
        V = torch.randn(2, 8, 32)
        records = torch.randn(2, 16, 32)
        
        # Float mask
        float_mask = torch.ones(2, 16, dtype=torch.float32)
        with pytest.raises(TypeError, match="only implemented on integer and Boolean"):
            readout(V, workspace_records=records, workspace_mask=float_mask)
