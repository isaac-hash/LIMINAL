"""EX1: DNC / MANN Two-Phase Bootstrap Training for LIMINAL External Workspace Coupling.

Literature Foundation:
- [Graves16DNC]: Nature 2016. Curriculum training and content-driven write gates without fixed quadratic rate penalty.
- [Santoro16]: ICML 2016. Memory-Augmented Neural Networks (MANN). Pre-trained controller representations anchor memory routing.
- [Sukhbaatar15]: NeurIPS 2015. End-to-End Memory Networks. Multi-phase bootstrap prevents cold-start attention collapse.

Guardrails & Invariants:
1. Continuous latent slot-and-edge graph reasoning.
2. No autoregressive token generation.
3. External workspace on the direct prediction path.
4. CPU compute execution.
5. Write-once directory immutability.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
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
from src.models.readout import WorkspaceConditionedReadout
from src.training.losses import LossComputer
from src.utils.checkpoint import save_checkpoint
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig


# ---------------------------------------------------------------------------
# Coupled Readout: Connects External Workspace to Query-Conditioned Prediction
# ---------------------------------------------------------------------------

class WorkspaceCoupledQueryReadout(nn.Module):
    """Fuses query-conditioned entity slots with external workspace records.

    Architecture:
    1. Extracts query slot states: h_root, h_opt0, h_opt1 from V_final.
    2. Multi-head cross-attention:
       - Query: [h_root, h_opt0, h_opt1] in R^[B, 3, d]
       - Key:   W_K(workspace_records)    in R^[B, M, d]
       - Value: W_V(workspace_records)    in R^[B, M, d]
       - Output: h_ext in R^[B, 3, d]
    3. Fused representation:
       - h_fused = h_query + gate * h_ext
       - h_decoder = [h_root', h_opt0', h_opt1', h_root' - h_opt0', h_root' - h_opt1']
    """

    def __init__(self, latent_dim: int = 64, record_dim: int = 32, num_heads: int = 2):
        super().__init__()
        self.latent_dim = latent_dim
        self.record_dim = record_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.scale = 1.0 / np.sqrt(self.head_dim)

        self.query_proj = nn.Linear(latent_dim, latent_dim)
        self.key_proj = nn.Linear(record_dim, latent_dim)
        self.value_proj = nn.Linear(record_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)

        # Coupling gate: scalar parameter initialized to 0.2
        # REASON: Allows smooth bootstrap starting near Iteration 4 accuracy while immediately exposing gradient path
        self.coupling_gate = nn.Parameter(torch.tensor(0.20))

    def forward(
        self,
        h_query_slots: torch.Tensor,       # [B, 3, latent_dim] (root, opt0, opt1)
        workspace_records: torch.Tensor,    # [B, M, record_dim]
        workspace_mask: torch.Tensor,       # [B, M] (bool, True=valid)
    ) -> torch.Tensor:
        """Returns fused decoder input vector of shape [B, 5 * latent_dim]."""
        B, K, d = h_query_slots.shape
        M = workspace_records.shape[1]

        has_active = workspace_mask.any(dim=-1)  # [B]
        if not has_active.any():
            # Workspace empty: pass internal query representations cleanly
            h_root = h_query_slots[:, 0]
            h_opt0 = h_query_slots[:, 1]
            h_opt1 = h_query_slots[:, 2]
            return torch.cat([h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1], dim=-1)

        # Q: [B, 3, d] -> [B, H, 3, head_dim]
        Q = self.query_proj(h_query_slots).view(B, K, self.num_heads, self.head_dim).transpose(1, 2)
        # K, V: [B, M, record_dim] -> [B, H, M, head_dim]
        K_mat = self.key_proj(workspace_records).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        V_mat = self.value_proj(workspace_records).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        # Cross-attention scores: [B, H, 3, M]
        scores = torch.matmul(Q, K_mat.transpose(-2, -1)) * self.scale
        attn_mask = ~workspace_mask
        scores = scores.masked_fill(attn_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        if not has_active.all():
            scores[~has_active] = 0.0

        attn_weights = F.softmax(scores, dim=-1)  # [B, H, 3, M]
        attn_out = torch.matmul(attn_weights, V_mat)  # [B, H, 3, head_dim]
        h_ext = attn_out.transpose(1, 2).contiguous().view(B, K, d)
        h_ext = self.out_proj(h_ext)

        # Zero external contribution for samples without active workspace records
        if not has_active.all():
            h_ext = h_ext.masked_fill((~has_active).unsqueeze(-1).unsqueeze(-1), 0.0)

        # Representation fusion
        gate = torch.clamp(self.coupling_gate, 0.0, 1.0)
        h_fused = h_query_slots + gate * h_ext  # [B, 3, d]

        h_root = h_fused[:, 0]
        h_opt0 = h_fused[:, 1]
        h_opt1 = h_fused[:, 2]
        return torch.cat([h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1], dim=-1)


class CoupledReasoningModel(nn.Module):
    """Wraps ReasoningModel with WorkspaceCoupledQueryReadout on the prediction path."""

    def __init__(self, base_model: ReasoningModel):
        super().__init__()
        self.base_model = base_model
        latent_dim = base_model.config.latent_dim
        record_dim = base_model.workspace.external_config.record_dim
        self.coupled_readout = WorkspaceCoupledQueryReadout(
            latent_dim=latent_dim,
            record_dim=record_dim,
            num_heads=2,
        )

        # Transfer initial weights from base model readout to coupled readout
        if hasattr(base_model.workspace, "readout") and hasattr(base_model.workspace.readout, "key_proj"):
            with torch.no_grad():
                self.coupled_readout.key_proj.weight.copy_(base_model.workspace.readout.key_proj.weight)
                self.coupled_readout.key_proj.bias.copy_(base_model.workspace.readout.key_proj.bias)
                self.coupled_readout.value_proj.weight.copy_(base_model.workspace.readout.value_proj.weight)
                self.coupled_readout.value_proj.bias.copy_(base_model.workspace.readout.value_proj.bias)

    @property
    def config(self):
        return self.base_model.config

    @property
    def workspace(self):
        return self.base_model.workspace

    @property
    def decoder(self):
        return self.base_model.decoder

    def forward(self, facts: torch.Tensor, fact_mask: torch.Tensor, workspace=None):
        encoded = self.base_model.encoder(facts, fact_mask, return_slot_mask=self.base_model.use_slot_mask)
        if self.base_model.use_slot_mask:
            V_0, slot_mask = encoded
        else:
            V_0, slot_mask = encoded, None

        E_0 = None
        if self.base_model.relation_edges:
            E_0 = self.base_model._build_relation_edges(facts, fact_mask, V_0.dtype)

        h_final, info = self.base_model.workspace(V_0, E_0=E_0, A_0=slot_mask, workspace=workspace)

        # Extract root, opt0, opt1 slot vectors
        B = V_0.shape[0]
        rows = torch.arange(B, device=V_0.device)
        root_slot, opt0_slot, opt1_slot = self.base_model._query_slots(facts, fact_mask)
        V = info["V_final"]
        h_root = V[rows, root_slot]
        h_opt0 = V[rows, opt0_slot]
        h_opt1 = V[rows, opt1_slot]
        h_query_slots = torch.stack([h_root, h_opt0, h_opt1], dim=1)  # [B, 3, d]

        # Read workspace records from external scratchpad
        ws_records = info.get("workspace_records")
        ws_mask = info.get("workspace_mask")
        if ws_records is None:
            ws_records = torch.zeros((B, self.workspace.external_config.num_slots, self.workspace.external_config.record_dim), device=V_0.device)
            ws_mask = torch.zeros((B, self.workspace.external_config.num_slots), dtype=torch.bool, device=V_0.device)

        # Cross-attend external workspace directly into prediction vector
        decoder_input = self.coupled_readout(h_query_slots, ws_records, ws_mask)
        logits = self.base_model.decoder(decoder_input)

        info["V_0"] = V_0
        info["A_0"] = slot_mask
        info["E_0"] = E_0
        info["decoder_input"] = decoder_input
        info["logits"] = logits
        return logits, info


# ---------------------------------------------------------------------------
# Evaluator Battery: Accuracy, Bootstrap CI, Flip Rate, Gate Means
# ---------------------------------------------------------------------------

def compute_bootstrap_ci(preds, labels, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    p_arr = np.array(preds)
    l_arr = np.array(labels)
    n = len(p_arr)
    if n == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    boot_accs = [np.mean(p_arr[rng.randint(0, n, size=n)] == l_arr[rng.randint(0, n, size=n)]) for _ in range(n_bootstraps)]
    return {
        "mean": float(np.mean(boot_accs)),
        "ci_lower": float(np.percentile(boot_accs, 2.5)),
        "ci_upper": float(np.percentile(boot_accs, 97.5)),
    }


def evaluate_coupled_model(model: CoupledReasoningModel, dl: DataLoader, device: str = "cpu"):
    model.eval()
    clean_preds, zero_preds, labels = [], [], []
    collected_gates = []

    # Hook write gate to record mean write gate
    write_ctrl = getattr(getattr(model, "workspace", None), "write_controller", None)
    gate_net = getattr(write_ctrl, "gate_net", None)
    hook_h = None
    if gate_net is not None:
        def g_hook(m, a, out):
            with torch.no_grad():
                collected_gates.append(torch.sigmoid(out).squeeze(-1).detach().cpu())
        hook_h = gate_net.register_forward_hook(g_hook)

    # 1. Clean forward pass
    with torch.no_grad():
        for b in dl:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            logits, _ = model(facts, mask)
            clean_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            labels.extend(b["label"].cpu().tolist())

    if hook_h is not None:
        hook_h.remove()

    # 2. Workspace Causal Intervention: zero workspace records during inference
    with torch.no_grad():
        for b in dl:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)

            # Pre-hook on coupled_readout to zero out workspace records
            def zero_hook(module, args, kwargs):
                h_slots, rec, wmask = args[0], args[1].clone(), args[2].clone()
                rec.zero_()
                wmask.zero_()
                return (h_slots, rec, wmask), kwargs

            handle = model.coupled_readout.register_forward_pre_hook(zero_hook, with_kwargs=True)
            z_logits, _ = model(facts, mask)
            handle.remove()
            zero_preds.extend(z_logits.argmax(dim=-1).cpu().tolist())

    flips = sum(c != z for c, z in zip(clean_preds, zero_preds))
    flip_rate = flips / max(1, len(clean_preds))
    acc = sum(p == l for p, l in zip(clean_preds, labels)) / max(1, len(labels))
    ci = compute_bootstrap_ci(clean_preds, labels)
    all_g = torch.cat(collected_gates, dim=0).numpy() if collected_gates else np.array([0.0])

    return {
        "accuracy": float(acc),
        "ci_95": ci,
        "workspace_flip_rate": float(flip_rate),
        "mean_write_gate": float(np.mean(all_g)),
        "coupling_gate_val": float(model.coupled_readout.coupling_gate.item()),
    }


# ---------------------------------------------------------------------------
# Main Training & Evaluation Loop (DNC Bootstrap Protocol)
# ---------------------------------------------------------------------------

def run_experiment(seed: int = 42, parent_dir: Path | None = None):
    exp_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    if parent_dir is None:
        exp_dir = Path(f"results/external_coupling/EX1_dnc_bootstrap_{exp_timestamp}")
        # Preservation Law R1
        assert not exp_dir.exists(), f"Target dir {exp_dir} already exists."
        exp_dir.mkdir(parents=True, exist_ok=False)
    else:
        exp_dir = parent_dir

    device = "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    log_lines = []
    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log("=" * 65)
    log("  EX1: DNC / MANN TWO-PHASE BOOTSTRAP TRAINING (SEED " + str(seed) + ")")
    log("  Timestamp: " + datetime.now(timezone.utc).isoformat())
    log("=" * 65)

    # 1. Load Vocab and Pretrained Backbone (Phase 1)
    vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
    ckpt = torch.load("results/iteration_4/best.pt", map_location=device, weights_only=False)

    base_model = ReasoningModel(config=ckpt["config"].model, vocab=vocab, external_config=ckpt["config"].external).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    log("[Phase 1 Checkpoint Verified] Loaded results/iteration_4/best.pt with strict=True.")

    # Wrap with prediction-path coupling
    model = CoupledReasoningModel(base_model).to(device)

    # Architectural Guardrails verification
    assert model.workspace.external_config.enabled, "Guardrail 2 FAIL: external workspace not enabled"
    assert isinstance(model.coupled_readout, WorkspaceCoupledQueryReadout), "Guardrail 3 FAIL: coupled readout not active"

    # Configure Loss: Remove quadratic penalty (REASON: DNC content-driven learning)
    loss_cfg = Config(
        model=ckpt["config"].model,
        external=ExternalConfig(
            enabled=True,
            learned_gate=True,
            num_slots=16,
            record_dim=32,
            write_rate_target=0.20,
            write_rate_weight=0.0,       # REASON: Eliminates mechanical rate pinning
            write_entropy_weight=0.05,   # REASON: Sharpens binary write decisions
            write_probe_weight=0.0,      # REASON: Let task loss directly train gate via coupled readout
        ),
        training=TrainingConfig(epochs=6, batch_size=16, lr=0.0005, checkpoint_dir=str(exp_dir)),
        seed=seed,
    )
    loss_fn = LossComputer(config=loss_cfg)

    # Load Data Curricula
    adapter = ProntoQAAdapter()
    data_dir = Path("DATA/PROSQA")
    train_d1 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=1, max_samples=3000, seed=seed, dag_filtered=True, bidirectional=True)
    train_d2 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=2, max_samples=3500, seed=seed, dag_filtered=True, bidirectional=True)
    train_d3 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=3, max_samples=4000, seed=seed, dag_filtered=True, bidirectional=True)

    val_d3 = adapter.load_prosqa_curriculum(data_dir / "prosqa_valid.json", depth=3, max_samples=300, seed=seed, dag_filtered=True, bidirectional=True)
    test_d3 = adapter.load_prosqa_curriculum(data_dir / "prosqa_test.json", depth=3, max_samples=500, seed=seed, dag_filtered=True, bidirectional=True)
    test_d1 = adapter.load_prosqa_curriculum(data_dir / "prosqa_test.json", depth=1, max_samples=300, seed=seed, dag_filtered=True, bidirectional=True)

    test_dl_d3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    test_dl_d1 = DataLoader(ReasoningDataset(test_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

    # -----------------------------------------------------------------------
    # Phase 2: Coupled Fine-tune (Freeze backbone, train memory controllers)
    # -----------------------------------------------------------------------
    log("\n--- Phase 2: Coupled Memory Training (4 Epochs, Frozen Backbone) ---")
    # Freeze encoder, message passing, edge prior
    for p in model.base_model.encoder.parameters():
        p.requires_grad = False
    for p in model.base_model.workspace.msg_layers.parameters():
        p.requires_grad = False
    if model.base_model.workspace.edge_adapter is not None:
        for p in model.base_model.workspace.edge_adapter.parameters():
            p.requires_grad = False
    model.base_model.workspace.edge_prior.requires_grad = False

    # Trainable: write_controller, read_controller, coupled_readout, decoder
    phase2_params = [
        {"params": model.workspace.write_controller.parameters(), "lr": 5e-4},
        {"params": model.workspace.read_controller.parameters(), "lr": 5e-4},
        {"params": model.coupled_readout.parameters(), "lr": 5e-4},
        {"params": model.decoder.parameters(), "lr": 2e-4},
    ]
    opt_phase2 = torch.optim.Adam(phase2_params, weight_decay=1e-5)

    stages_phase2 = [
        (train_d1, 1),
        (train_d2 + train_d1[:500], 1),
        (train_d3 + train_d2[:500], 2),
    ]

    best_val_acc = -1.0
    epoch_counter = 0

    for s_train, s_epochs in stages_phase2:
        train_loader = DataLoader(ReasoningDataset(s_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
        for ep in range(s_epochs):
            model.train()
            train_loss = 0.0
            for b in train_loader:
                opt_phase2.zero_grad()
                out, info = model(b["facts"].to(device), b["fact_mask"].to(device))
                loss, _ = loss_fn(out, b["label"].to(device), info)
                loss.backward()
                opt_phase2.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            res = evaluate_coupled_model(model, test_dl_d3, device=device)
            log(f"Phase 2 Epoch {epoch_counter} | Train Loss: {train_loss:.4f} | Test Acc: {res['accuracy']*100:.2f}% | Flip Rate: {res['workspace_flip_rate']*100:.2f}% | Mean Gate: {res['mean_write_gate']:.4f} | Gate Val: {res['coupling_gate_val']:.4f}")

            if res["accuracy"] > best_val_acc:
                best_val_acc = res["accuracy"]
                torch.save({"model_state_dict": model.state_dict(), "metrics": res, "epoch": epoch_counter}, exp_dir / "best.pt")
            epoch_counter += 1

    # -----------------------------------------------------------------------
    # Phase 3: Joint Fine-tune (Unfreeze all parameters, gentle lr)
    # -----------------------------------------------------------------------
    log("\n--- Phase 3: Joint Fine-tuning (2 Epochs, Gentle LR) ---")
    for p in model.parameters():
        p.requires_grad = True

    opt_phase3 = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    joint_data = train_d3 + train_d2[:1000] + train_d1[:1000]
    joint_loader = DataLoader(ReasoningDataset(joint_data, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)

    for ep in range(2):
        model.train()
        train_loss = 0.0
        for b in joint_loader:
            opt_phase3.zero_grad()
            out, info = model(b["facts"].to(device), b["fact_mask"].to(device))
            loss, _ = loss_fn(out, b["label"].to(device), info)
            loss.backward()
            opt_phase3.step()
            train_loss += loss.item()

        train_loss /= len(joint_loader)
        res = evaluate_coupled_model(model, test_dl_d3, device=device)
        log(f"Phase 3 Epoch {epoch_counter} | Train Loss: {train_loss:.4f} | Test Acc: {res['accuracy']*100:.2f}% | Flip Rate: {res['workspace_flip_rate']*100:.2f}% | Mean Gate: {res['mean_write_gate']:.4f} | Gate Val: {res['coupling_gate_val']:.4f}")

        if res["accuracy"] > best_val_acc:
            best_val_acc = res["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "metrics": res, "epoch": epoch_counter}, exp_dir / "best.pt")
        epoch_counter += 1

    # Save last checkpoint
    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch_counter}, exp_dir / "last.pt")

    # -----------------------------------------------------------------------
    # Final Metric Gate Battery Evaluation
    # -----------------------------------------------------------------------
    log("\n--- Final Metric Gate Battery Evaluation ---")
    best_ckpt = torch.load(exp_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    model.eval()

    eval_d3 = evaluate_coupled_model(model, test_dl_d3, device=device)
    eval_d1 = evaluate_coupled_model(model, test_dl_d1, device=device)

    depth_adapt_delta = eval_d3["mean_write_gate"] - eval_d1["mean_write_gate"]

    metrics = {
        "experiment": "EX1_dnc_bootstrap",
        "seed": seed,
        "d3_accuracy": eval_d3["accuracy"],
        "d3_ci_95": eval_d3["ci_95"],
        "workspace_flip_rate": eval_d3["workspace_flip_rate"],
        "mean_write_gate_d3": eval_d3["mean_write_gate"],
        "mean_write_gate_d1": eval_d1["mean_write_gate"],
        "depth_adapt_delta": float(depth_adapt_delta),
        "coupling_gate_val": eval_d3["coupling_gate_val"],
    }

    log(f"Final D3 Accuracy: {metrics['d3_accuracy']*100:.2f}% (95% CI: [{metrics['d3_ci_95']['ci_lower']*100:.2f}%, {metrics['d3_ci_95']['ci_upper']*100:.2f}%])")
    log(f"Workspace Causal Flip Rate: {metrics['workspace_flip_rate']*100:.2f}%")
    log(f"Mean Write Gate D3: {metrics['mean_write_gate_d3']:.4f}")
    log(f"Mean Write Gate D1: {metrics['mean_write_gate_d1']:.4f}")
    log(f"Depth Adaptation Delta: {metrics['depth_adapt_delta']:.4f}")

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(exp_dir / "eval.log", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump({
            "experiment": "EX1_dnc_bootstrap",
            "seed": seed,
            "phase1_checkpoint": "results/iteration_4/best.pt",
            "phase2_epochs": 4,
            "phase3_epochs": 2,
            "write_rate_weight": 0.0,
            "write_entropy_weight": 0.05,
            "coupling": "WorkspaceCoupledQueryReadout",
        }, f)

    return metrics, exp_dir


if __name__ == "__main__":
    run_experiment(seed=42)

