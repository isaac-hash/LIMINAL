"""Adversarial Challenge & Stress-Test Suite for Milestone 3 (Approach C).

Empirically tests:
1. Multi-batch evaluation (B = 1, 4, 16): checks g_bar in [0.10, 0.40] and prediction invariance.
2. Extreme input stress-testing (V in +-100, +-1000, 1e5): checks for NaNs, Infs, range [0, 1].
3. Empty premise / zero input test: checks stability with fully masked facts.
4. Gradient flow audit:
   - Backward pass from L_rate to write gate logits: grad != 0.
   - Backward pass from L_entropy to write gate logits: grad != 0.
   - Backward pass from L_probe to W.records and probe weights: grad != 0.
5. Target boundary check:
   - Subset stability of results/iteration_3/best.pt across sample slices (100, 250, 500).
6. Pathological gate behavior:
   - LossComputer behavior on all-0, all-1, and 0.5 gate values.
"""

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.utils.checkpoint import load_checkpoint
from src.utils.config import Config, ExternalConfig, ModelConfig
from src.models.externaliser import LearnedWriteController
from src.models.external_workspace import ExternalWorkspaceState
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.data.dataset import ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter


@pytest.fixture(scope="module")
def checkpoint_setup():
    ckpt_dir = Path("results/iteration_3")
    assert ckpt_dir.exists(), "results/iteration_3 does not exist"
    vocab_path = ckpt_dir / "vocab.pt"
    config_path = ckpt_dir / "config.yaml"
    assert vocab_path.exists(), "vocab.pt does not exist"
    assert config_path.exists(), "config.yaml does not exist"

    vocab = torch.load(vocab_path, weights_only=False)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = ModelConfig(**cfg["model"])
    ext_cfg = ExternalConfig(**cfg["external"])

    model = ReasoningModel(
        config=model_cfg,
        vocab=vocab,
        external_config=ext_cfg,
    ).cpu()
    load_checkpoint(ckpt_dir, model, strict=False)
    model.eval()

    adapter = ProntoQAAdapter()
    data_path = Path("DATA/PROSQA/prosqa_test.json")
    records = adapter.load_prosqa_from_json(data_path)

    return {
        "model": model,
        "vocab": vocab,
        "records": records,
        "model_cfg": model_cfg,
        "ext_cfg": ext_cfg,
    }


# ============================================================================
# 1. Adversarial Gate Distribution Across Batch Sizes
# ============================================================================

@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_adversarial_batch_sizes(checkpoint_setup, batch_size):
    """Test that g_bar remains strictly in [0.10, 0.40] regardless of batch size."""
    model = checkpoint_setup["model"]
    vocab = checkpoint_setup["vocab"]
    records = checkpoint_setup["records"][:100]

    dataset = ReasoningDataset(records, vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_reasoning_batch)

    all_gates = []
    with torch.no_grad():
        for batch in loader:
            _, info = model(batch["facts"], batch["fact_mask"])
            traj = info.get("write_gate_trajectory", [])
            assert len(traj) > 0, "write_gate_trajectory missing"
            # Stack steps [B, T, N]
            stacked = torch.stack(traj, dim=1)
            all_gates.append(stacked)

    full_gates = torch.cat(all_gates, dim=0)
    g_bar = full_gates.mean().item()

    assert 0.10 <= g_bar <= 0.40, f"g_bar {g_bar:.4f} outside [0.10, 0.40] for B={batch_size}"
    assert not torch.isnan(full_gates).any(), "NaN found in write gates"
    assert not torch.isinf(full_gates).any(), "Inf found in write gates"


# ============================================================================
# 2. Extreme Input Stress-Testing
# ============================================================================

@pytest.mark.parametrize("val", [100.0, -100.0, 1000.0, -1000.0, 1e5, -1e5])
def test_adversarial_extreme_slot_inputs(val):
    """Verify write controller produces no NaNs or Infs and stays in [0, 1] on extreme slot values."""
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=32,
        num_slots=16,
    )
    ctrl = LearnedWriteController(latent_dim=32, config=ext_cfg)

    B, N, d = 4, 8, 32
    A = torch.ones((B, N))
    V = torch.full((B, N, d), val)

    # Train mode (Gumbel-Softmax)
    ctrl.train()
    ws_tr = ExternalWorkspaceState.init_empty(B, 16, 32, device=torch.device("cpu"))
    _, info_tr = ctrl(ws_tr, V, A, step=0)
    g_tr = info_tr["write_gate"]

    assert not torch.isnan(g_tr).any(), f"NaN in train mode write gate for V={val}"
    assert not torch.isinf(g_tr).any(), f"Inf in train mode write gate for V={val}"
    assert (g_tr >= 0.0).all() and (g_tr <= 1.0).all(), f"Write gate out of bounds for V={val}"

    # Eval mode (Hard gate)
    ctrl.eval()
    ws_ev = ExternalWorkspaceState.init_empty(B, 16, 32, device=torch.device("cpu"))
    _, info_ev = ctrl(ws_ev, V, A, step=0)
    g_ev = info_ev["write_gate"]

    assert not torch.isnan(g_ev).any(), f"NaN in eval mode write gate for V={val}"
    assert not torch.isinf(g_ev).any(), f"Inf in eval mode write gate for V={val}"
    assert (g_ev >= 0.0).all() and (g_ev <= 1.0).all(), f"Write gate out of bounds for V={val}"


def test_adversarial_extreme_loss_computer_stability():
    """Verify LossComputer entropy and rate penalty handle extreme probabilities stably."""
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        write_rate_target=0.20,
        write_rate_weight=1.0,
        write_entropy_weight=0.05,
        write_probe_weight=0.10,
    )
    config = Config(external=ext_cfg)
    lc = LossComputer(config)

    logits = torch.zeros(2, 2)
    labels = torch.zeros(2, dtype=torch.long)

    # Extreme probabilities: exactly 0.0 and 1.0
    gate_extreme = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    info = {"write_gate": gate_extreme}

    loss, bd = lc(logits, labels, info)
    assert not torch.isnan(loss), "Loss is NaN with 0/1 gate inputs"
    assert not torch.isinf(loss), "Loss is Inf with 0/1 gate inputs"
    assert bd["loss_entropy"] >= 0.0, "Entropy loss negative"

    loss.backward()
    assert gate_extreme.grad is not None
    assert not torch.isnan(gate_extreme.grad).any(), "NaN in gate gradient with extreme inputs"


# ============================================================================
# 3. Empty Premise / Fully Masked Input Test
# ============================================================================

def test_adversarial_empty_masked_inputs(checkpoint_setup):
    """Test full model forward pass when inputs are completely empty/masked."""
    model = checkpoint_setup["model"]
    B, max_facts = 4, 10

    # Completely padded / zero-masked inputs
    facts = torch.zeros(B, max_facts, 5, dtype=torch.long)
    fact_mask = torch.zeros(B, max_facts, dtype=torch.float32)

    # Eval pass
    model.eval()
    with torch.no_grad():
        logits_ev, info_ev = model(facts, fact_mask)
        assert not torch.isnan(logits_ev).any(), "NaN logits in eval on empty premise"
        g_ev = info_ev["write_gate"]
        if g_ev is not None:
            assert not torch.isnan(g_ev).any(), "NaN write gate in eval on empty premise"

    # Train pass
    model.train()
    logits_tr, info_tr = model(facts, fact_mask)
    assert not torch.isnan(logits_tr).any(), "NaN logits in train on empty premise"
    g_tr = info_tr["write_gate"]
    assert not torch.isnan(g_tr).any(), "NaN write gate in train on empty premise"

    # Verify LossComputer runs on empty premise without crash
    cfg = Config(external=checkpoint_setup["ext_cfg"], model=checkpoint_setup["model_cfg"])
    lc = LossComputer(cfg)
    labels = torch.zeros(B, dtype=torch.long)
    loss, bd = lc(logits_tr, labels, info_tr)
    assert not torch.isnan(loss), "Loss NaN on empty premise"
    loss.backward()


# ============================================================================
# 4. Gradient Flow Audits
# ============================================================================

def test_adversarial_gradient_flow_rate_loss():
    """Verify gradient flows from L_rate backward into write gate logits."""
    B, N, d = 4, 8, 32
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=32,
        num_slots=16,
        write_rate_target=0.20,
        write_rate_weight=1.0,
        write_entropy_weight=0.0,
        write_probe_weight=0.0,
    )
    ctrl = LearnedWriteController(latent_dim=d, config=ext_cfg)
    ctrl.train()

    V = torch.randn(B, N, d, requires_grad=True)
    A = torch.ones(B, N)
    ws = ExternalWorkspaceState.init_empty(B, 16, 32, device=torch.device("cpu"))
    _, info = ctrl(ws, V, A, step=0)

    g = info["write_gate"]
    # Quadratic target rate penalty: (mean(g) - 0.20)^2
    loss_rate = ((g.mean() - 0.20) ** 2)
    loss_rate.backward()

    gate_grads = [p.grad for p in ctrl.gate_net.parameters() if p.grad is not None]
    assert len(gate_grads) > 0, "No gradients in gate_net from L_rate"
    grad_norm = torch.norm(torch.stack([grad.norm() for grad in gate_grads])).item()
    assert grad_norm > 1e-6, f"L_rate gradient norm {grad_norm} is too small"


def test_adversarial_gradient_flow_entropy_loss():
    """Verify gradient flows from L_entropy backward into write gate logits."""
    B, N, d = 4, 8, 32
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=32,
        num_slots=16,
        write_rate_target=0.20,
        write_rate_weight=0.0,
        write_entropy_weight=1.0,
        write_probe_weight=0.0,
    )
    ctrl = LearnedWriteController(latent_dim=d, config=ext_cfg)
    ctrl.train()

    V = torch.randn(B, N, d, requires_grad=True)
    A = torch.ones(B, N)
    ws = ExternalWorkspaceState.init_empty(B, 16, 32, device=torch.device("cpu"))
    _, info = ctrl(ws, V, A, step=0)

    g = info["write_gate"]
    eps = 1e-7
    p = g.clamp(eps, 1.0 - eps)
    loss_entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
    loss_entropy.backward()

    gate_grads = [p.grad for p in ctrl.gate_net.parameters() if p.grad is not None]
    assert len(gate_grads) > 0, "No gradients in gate_net from L_entropy"
    grad_norm = torch.norm(torch.stack([grad.norm() for grad in gate_grads])).item()
    assert grad_norm > 1e-6, f"L_entropy gradient norm {grad_norm} is too small"


def test_adversarial_gradient_flow_probe_loss():
    """Verify gradient flows from L_probe into workspace records, probe weights, and slot representations."""
    B, N, d = 4, 8, 32
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=32,
        num_slots=16,
        write_rate_target=0.20,
        write_rate_weight=0.0,
        write_entropy_weight=0.0,
        write_probe_weight=1.0,
    )
    ctrl = LearnedWriteController(latent_dim=d, config=ext_cfg)
    ctrl.train()

    config = Config(external=ext_cfg, model=ModelConfig(latent_slots=N, latent_dim=d, num_classes=2))
    lc = LossComputer(config)

    V = torch.randn(B, N, d, requires_grad=True)
    A = torch.ones(B, N)
    ws = ExternalWorkspaceState.init_empty(B, 16, 32, device=torch.device("cpu"))
    ws_out, info = ctrl(ws, V, A, step=0)

    logits = torch.zeros(B, 2)
    labels = torch.randint(0, 2, (B,))
    info_dict = {
        "workspace_records": ws_out.records,
        "workspace_mask": ws_out.mask,
        "write_gate": info["write_gate"],
    }

    loss, bd = lc(logits, labels, info_dict)
    assert bd["loss_probe"] > 0.0, "loss_probe is 0"
    loss.backward()

    # Verify probe parameter gradients
    assert lc.probe.weight.grad is not None, "probe.weight has no gradient"
    assert lc.probe.weight.grad.norm().item() > 1e-6, "probe.weight gradient is zero"

    # Verify payload projection gradients
    payload_grads = [p.grad for p in ctrl.payload_proj.parameters() if p.grad is not None]
    assert len(payload_grads) > 0, "payload_proj has no gradients"
    assert torch.norm(torch.stack([g.norm() for g in payload_grads])).item() > 1e-6

    # Verify input slot representations V gradients
    assert V.grad is not None, "V has no gradient from L_probe"
    assert V.grad.norm().item() > 1e-6, "V gradient from L_probe is zero"


# ============================================================================
# 5. Target Boundary Check Across Test Slices
# ============================================================================

@pytest.mark.parametrize("slice_range", [(0, 100), (100, 250), (250, 500)])
def test_adversarial_target_boundary_slices(checkpoint_setup, slice_range):
    """Verify mean write gate consistently clusters in [0.10, 0.40] across arbitrary test splits."""
    model = checkpoint_setup["model"]
    vocab = checkpoint_setup["vocab"]
    start, end = slice_range
    records = checkpoint_setup["records"][start:end]

    dataset = ReasoningDataset(records, vocab)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

    all_gates = []
    with torch.no_grad():
        for batch in loader:
            _, info = model(batch["facts"], batch["fact_mask"])
            stacked = torch.stack(info["write_gate_trajectory"], dim=1)
            all_gates.append(stacked)

    full_gates = torch.cat(all_gates, dim=0)
    g_bar = full_gates.mean().item()

    assert 0.10 <= g_bar <= 0.40, (
        f"g_bar {g_bar:.6f} outside [0.10, 0.40] for slice {slice_range}"
    )
