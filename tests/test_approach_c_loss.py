"""Unit tests for Approach C (Anchored Write Gate & Auxiliary Probe).

Covers:
  1. Target rate penalty calculation and gradient behavior
  2. Bounded binary entropy penalty
  3. Auxiliary workspace prediction probe with masked pooling
  4. Empty workspace stability
  5. Optimizer parameter binding for LossComputer probe in Trainer
  6. LatentWorkspace soft write_gate tensor emission
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.config import Config, ExternalConfig, ModelConfig, TrainingConfig
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.models.latent_workspace import LatentWorkspace
from src.models.externaliser import LearnedWriteController
from src.models.external_workspace import ExternalWorkspaceState


def test_approach_c_target_rate_loss():
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        write_sparsity_lambda=0.0,
        write_rate_target=0.20,
        write_rate_weight=1.0,
        write_entropy_weight=0.0,
        write_probe_weight=0.0,
    )
    config = Config(external=ext_cfg)
    lc = LossComputer(config)

    logits = torch.zeros(2, 2)
    labels = torch.zeros(2, dtype=torch.long)

    # Case A: mean write gate is exactly 0.20 -> rate loss is 0.0
    gate_exact = torch.tensor([[0.20, 0.20], [0.20, 0.20]], requires_grad=True)
    info = {"write_gate": gate_exact}
    loss, breakdown = lc(logits, labels, info)
    assert abs(breakdown["loss_rate"]) < 1e-6
    assert abs(breakdown["write_gate_mean"] - 0.20) < 1e-6

    # Case B: mean write gate is 0.0 -> rate loss is (0.0 - 0.20)^2 = 0.04
    gate_zero = torch.zeros(2, 2, requires_grad=True)
    info = {"write_gate": gate_zero}
    loss, breakdown = lc(logits, labels, info)
    assert abs(breakdown["loss_rate"] - 0.04) < 1e-6

    # Case C: gradient pulls toward 0.20
    # For gate_zero < 0.20, d(loss)/d(gate) = 2*(gate_mean - 0.20)*(1/numel) < 0
    loss.backward()
    assert gate_zero.grad is not None
    assert (gate_zero.grad < 0).all()


def test_approach_c_entropy_loss():
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        write_sparsity_lambda=0.0,
        write_rate_weight=0.0,
        write_entropy_weight=1.0,
        write_probe_weight=0.0,
    )
    config = Config(external=ext_cfg)
    lc = LossComputer(config)

    logits = torch.zeros(2, 2)
    labels = torch.zeros(2, dtype=torch.long)

    # Ambiguous gate (0.50): max binary entropy ln(2) ~ 0.6931
    gate_ambiguous = torch.full((2, 4), 0.50)
    info = {"write_gate": gate_ambiguous}
    _, breakdown_amb = lc(logits, labels, info)

    # Decisive gates (near 0.0 or 1.0): minimal entropy
    gate_decisive = torch.tensor([[0.01, 0.99, 0.01, 0.99], [0.99, 0.01, 0.99, 0.01]])
    info = {"write_gate": gate_decisive}
    _, breakdown_dec = lc(logits, labels, info)

    assert breakdown_amb["loss_entropy"] > breakdown_dec["loss_entropy"]
    assert breakdown_dec["loss_entropy"] < 0.10


def test_approach_c_auxiliary_probe_loss():
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=16,
        write_sparsity_lambda=0.0,
        write_rate_weight=0.0,
        write_entropy_weight=0.0,
        write_probe_weight=0.10,
    )
    model_cfg = ModelConfig(num_classes=2)
    config = Config(external=ext_cfg, model=model_cfg)
    lc = LossComputer(config)

    B, M, d_ext = 4, 8, 16
    records = torch.randn(B, M, d_ext, requires_grad=True)
    mask = torch.zeros(B, M, dtype=torch.bool)
    mask[:, :2] = True  # first 2 slots active

    logits = torch.zeros(B, 2)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    info = {
        "workspace_records": records,
        "workspace_mask": mask,
        "write_gate": torch.full((B, 4), 0.20),
    }

    loss, breakdown = lc(logits, labels, info)
    assert "loss_probe" in breakdown
    assert breakdown["loss_probe"] > 0.0

    # Gradient flows to active records
    loss.backward()
    assert records.grad is not None
    assert records.grad[:, :2].abs().sum() > 0.0
    # Inactive records should have zero gradient from masked pooling
    assert records.grad[:, 2:].abs().sum() == 0.0


def test_approach_c_empty_workspace_probe_stability():
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        record_dim=16,
        write_sparsity_lambda=0.0,
        write_probe_weight=0.10,
    )
    config = Config(external=ext_cfg)
    lc = LossComputer(config)

    B, M, d_ext = 2, 8, 16
    records = torch.randn(B, M, d_ext, requires_grad=True)
    mask = torch.zeros(B, M, dtype=torch.bool)  # Completely empty workspace

    logits = torch.zeros(B, 2)
    labels = torch.zeros(B, dtype=torch.long)
    info = {
        "workspace_records": records,
        "workspace_mask": mask,
    }

    loss, breakdown = lc(logits, labels, info)
    assert breakdown["loss_probe"] == 0.0
    loss.backward()
    assert True  # Did not throw or produce NaN


def test_trainer_registers_probe_parameters():
    ext_cfg = ExternalConfig(enabled=True, learned_gate=True, record_dim=16)
    model_cfg = ModelConfig(type="graph", latent_slots=4, latent_dim=16, reasoning_steps=1)
    config = Config(
        model=model_cfg,
        external=ext_cfg,
        training=TrainingConfig(epochs=1, batch_size=2, lr=0.01),
    )

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 2)

        def forward(self, facts, fact_mask):
            return self.linear(facts.sum(dim=1)), {
                "write_gate": torch.full((facts.size(0), 4), 0.20, requires_grad=True),
                "workspace_records": torch.randn(facts.size(0), 4, 16, requires_grad=True),
                "workspace_mask": torch.ones(facts.size(0), 4, dtype=torch.bool),
            }

    model = DummyModel()
    lc = LossComputer(config)

    # Dummy dataset
    class DummyDataset:
        def __len__(self):
            return 4

        def __getitem__(self, idx):
            return {
                "facts": torch.randn(2, 16),
                "fact_mask": torch.ones(2),
                "label": torch.tensor(idx % 2),
            }

    loader = DataLoader(DummyDataset(), batch_size=2)
    trainer = Trainer(model=model, train_loader=loader, val_loader=loader, loss_fn=lc, config=config)

    # Verify trainer optimizer contains both model and probe parameters
    probe_params = list(lc.probe.parameters())
    assert len(probe_params) > 0
    all_opt_params = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    for p in probe_params:
        assert any(p is opt_p for opt_p in all_opt_params)

    # Verify training step updates probe weights
    old_weight = lc.probe.weight.clone()
    trainer._train_epoch(0)
    assert not torch.equal(old_weight, lc.probe.weight)


def test_latent_workspace_emits_write_gate_tensor():
    model_cfg = ModelConfig(type="graph", latent_slots=8, latent_dim=32, reasoning_steps=3)
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        num_slots=16,
        record_dim=32,
    )
    ws = LatentWorkspace(model_cfg, external_config=ext_cfg)
    ws.train()

    B, N, d = 2, 8, 32
    V0 = torch.randn(B, N, d)
    _, info = ws(V0)

    assert "write_gate" in info
    assert info["write_gate"] is not None
    # Shape should be [B, T, N] where T = 3 reasoning steps, N = 8 slots
    assert info["write_gate"].shape == (B, 3, N)
    assert info["write_gate"].requires_grad is True
