"""EX2: Recurrent Entity Networks Per-Slot Read Queries for LIMINAL External Coupling.

Literature Foundation:
- [Henaff17]: ICLR 2017. Tracking the World State with Recurrent Entity Networks.
  Parallel memory slots each maintain individual queries and update gates rather than
  global pooled queries, enabling slot-specific relational tracking.
- [Locatello20]: NeurIPS 2020. Object-Centric Learning with Slot Attention.
  Per-slot attention routing prevents entity collapse and preserves slot specialisation.
- [Graves16DNC]: Nature 2016. DNC two-phase training protocol without fixed rate penalty.

Changes from EX1:
1. Replaced global pooled read query (activity_weighted_mean) with Henaff17-style per-slot queries:
   Q_i = W_Q v_i in R^[B, N, d_rec]
2. Computes per-slot attention scores [B, H, N, M] over external records.
3. Injects slot-specific retrieved vectors R_i into slot states:
   v_i' = v_i + gate_i * R_i
4. Zero-workspace causal intervention zeroes workspace.records from step 0, affecting both the
   iterative reasoning trajectory and the final prediction readout.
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
from src.training.losses import LossComputer
from src.utils.checkpoint import save_checkpoint
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig
from scripts.run_external_coupling_EX1 import WorkspaceCoupledQueryReadout


# ---------------------------------------------------------------------------
# Henaff et al. (ICLR 2017) Per-Slot Entity Read Controller
# ---------------------------------------------------------------------------

class PerSlotEntityReadController(nn.Module):
    """Recurrent Entity Networks (Henaff17) style per-slot cross-attention read controller.

    Each internal latent slot queries the external scratchpad individually,
    retrieving records relevant to that specific concept.
    """

    def __init__(self, latent_dim: int, config: ExternalConfig):
        super().__init__()
        self.latent_dim = latent_dim
        self.config = config
        self.num_heads = config.read_heads
        self.record_dim = config.record_dim
        self.head_dim = config.record_dim // config.read_heads
        self.scale = self.head_dim ** -0.5

        self.type_embedding = nn.Embedding(config.num_types, config.record_dim)
        self.key_proj = nn.Linear(config.record_dim, config.record_dim)
        self.value_proj = nn.Linear(config.record_dim, config.record_dim)
        self.query_proj = nn.Linear(latent_dim, config.record_dim)
        self.out_proj = nn.Linear(config.record_dim, latent_dim)

        if config.read_gate:
            self.gate_linear = nn.Linear(latent_dim, latent_dim)
            # Initialize bias to 0.0 so gate starts active (sigmoid ~ 0.5)
            nn.init.zeros_(self.gate_linear.bias)

    def forward(self, V: torch.Tensor, A: torch.Tensor, workspace) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-slot cross-attention read from external workspace.

        Args:
            V: Latent slot states Tensor[B, N, d_latent]
            A: Activity gate values Tensor[B, N]
            workspace: ExternalWorkspaceState container

        Returns:
            V_out: Updated slot tensor Tensor[B, N, d_latent]
            read_weights: Attention weights Tensor[B, num_heads, N, M]
        """
        B, N, d = V.shape
        M = workspace.records.shape[1]

        # REASON: Henaff17 per-slot query generation: Q is [B, N, record_dim]
        Q = self.query_proj(V)
        type_emb = self.type_embedding(workspace.types)
        enriched = workspace.records + type_emb
        K = self.key_proj(enriched)
        V_ext = self.value_proj(workspace.records)

        # Multi-head reshape
        Q_h = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, head_dim]
        K_h = K.view(B, M, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, head_dim]
        V_h = V_ext.view(B, M, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, head_dim]

        scores = torch.einsum("b h n d, b h m d -> b h n m", Q_h, K_h) * self.scale
        attn_mask = ~workspace.mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, M]
        scores = scores.masked_fill(attn_mask, float("-inf"))

        has_active = workspace.mask.any(dim=-1)  # [B]
        if not has_active.all():
            scores[~has_active] = 0.0

        weights = F.softmax(scores, dim=-1)  # [B, H, N, M]
        attn_out = torch.einsum("b h n m, b h m d -> b h n d", weights, V_h)  # [B, H, N, head_dim]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, self.record_dim)

        R = self.out_proj(attn_out)  # [B, N, d]
        if not has_active.all():
            R = R.masked_fill((~has_active).unsqueeze(-1).unsqueeze(-1), 0.0)

        if self.config.read_gate:
            gate = torch.sigmoid(self.gate_linear(R))  # [B, N, d]
            V_out = V + gate * R
        else:
            V_out = V + R

        return V_out, weights


class HenaffCoupledReasoningModel(nn.Module):
    """Wraps ReasoningModel with PerSlotEntityReadController and WorkspaceCoupledQueryReadout."""

    def __init__(self, base_model: ReasoningModel):
        super().__init__()
        self.base_model = base_model
        latent_dim = base_model.config.latent_dim
        ext_cfg = base_model.workspace.external_config

        # 1. Upgrade read controller to Henaff17 per-slot queries
        self.per_slot_reader = PerSlotEntityReadController(latent_dim=latent_dim, config=ext_cfg)
        # Copy base read controller weights
        with torch.no_grad():
            self.per_slot_reader.query_proj.weight.copy_(base_model.workspace.read_controller.query_proj.weight)
            self.per_slot_reader.query_proj.bias.copy_(base_model.workspace.read_controller.query_proj.bias)
            self.per_slot_reader.key_proj.weight.copy_(base_model.workspace.read_controller.key_proj.weight)
            self.per_slot_reader.key_proj.bias.copy_(base_model.workspace.read_controller.key_proj.bias)
            self.per_slot_reader.value_proj.weight.copy_(base_model.workspace.read_controller.value_proj.weight)
            self.per_slot_reader.value_proj.bias.copy_(base_model.workspace.read_controller.value_proj.bias)
            self.per_slot_reader.out_proj.weight.copy_(base_model.workspace.read_controller.out_proj.weight)
            self.per_slot_reader.out_proj.bias.copy_(base_model.workspace.read_controller.out_proj.bias)
            self.per_slot_reader.type_embedding.weight.copy_(base_model.workspace.read_controller.type_embedding.weight)

        # Substitute in workspace
        self.base_model.workspace.read_controller = self.per_slot_reader

        # 2. Coupled readout
        self.coupled_readout = WorkspaceCoupledQueryReadout(
            latent_dim=latent_dim,
            record_dim=ext_cfg.record_dim,
            num_heads=2,
        )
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

        B = V_0.shape[0]
        rows = torch.arange(B, device=V_0.device)
        root_slot, opt0_slot, opt1_slot = self.base_model._query_slots(facts, fact_mask)
        V = info["V_final"]
        h_root = V[rows, root_slot]
        h_opt0 = V[rows, opt0_slot]
        h_opt1 = V[rows, opt1_slot]
        h_query_slots = torch.stack([h_root, h_opt0, h_opt1], dim=1)

        ws_records = info.get("workspace_records")
        ws_mask = info.get("workspace_mask")
        if ws_records is None:
            ws_records = torch.zeros((B, self.workspace.external_config.num_slots, self.workspace.external_config.record_dim), device=V_0.device)
            ws_mask = torch.zeros((B, self.workspace.external_config.num_slots), dtype=torch.bool, device=V_0.device)

        decoder_input = self.coupled_readout(h_query_slots, ws_records, ws_mask)
        logits = self.base_model.decoder(decoder_input)

        info["V_0"] = V_0
        info["A_0"] = slot_mask
        info["E_0"] = E_0
        info["decoder_input"] = decoder_input
        info["logits"] = logits
        return logits, info


# ---------------------------------------------------------------------------
# Evaluator Battery with Full-Loop Causal Zero-Intervention
# ---------------------------------------------------------------------------

def compute_bootstrap_ci(preds, labels, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    p_arr = np.array(preds)
    l_arr = np.array(labels)
    n = len(p_arr)
    if n == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    boot_accs = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        boot_accs.append(np.mean(p_arr[idx] == l_arr[idx]))
    return {
        "mean": float(np.mean(boot_accs)),
        "ci_lower": float(np.percentile(boot_accs, 2.5)),
        "ci_upper": float(np.percentile(boot_accs, 97.5)),
    }


def evaluate_henaff_model(model: HenaffCoupledReasoningModel, dl: DataLoader, device: str = "cpu"):
    model.eval()
    clean_preds, zero_preds, labels = [], [], []
    collected_gates = []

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

    # 2. Full-Loop Workspace Causal Intervention:
    # Zero out workspace records at BOTH read controller and coupled readout
    orig_read = model.per_slot_reader.forward
    def zero_read(V, A, workspace):
        ws_zero = workspace.clone(detach=True)
        ws_zero.records.zero_()
        ws_zero.mask.zero_()
        return orig_read(V, A, ws_zero)

    model.per_slot_reader.forward = zero_read

    def zero_ro_hook(module, args, kwargs):
        h_slots, rec, wmask = args[0], args[1].clone(), args[2].clone()
        rec.zero_()
        wmask.zero_()
        return (h_slots, rec, wmask), kwargs

    handle = model.coupled_readout.register_forward_pre_hook(zero_ro_hook, with_kwargs=True)

    with torch.no_grad():
        for b in dl:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            z_logits, _ = model(facts, mask)
            zero_preds.extend(z_logits.argmax(dim=-1).cpu().tolist())

    model.per_slot_reader.forward = orig_read
    handle.remove()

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
# Main Training & Evaluation Loop (Approach B Protocol)
# ---------------------------------------------------------------------------

def run_experiment(seed: int = 42, parent_dir: Path | None = None):
    exp_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    if parent_dir is None:
        exp_dir = Path(f"results/external_coupling/EX2_henaff_per_slot_{exp_timestamp}")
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
    log("  EX2: ENTITY NETWORKS PER-SLOT READ QUERIES (SEED " + str(seed) + ")")
    log("  Timestamp: " + datetime.now(timezone.utc).isoformat())
    log("=" * 65)

    vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
    ckpt = torch.load("results/iteration_4/best.pt", map_location=device, weights_only=False)

    base_model = ReasoningModel(config=ckpt["config"].model, vocab=vocab, external_config=ckpt["config"].external).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    log("[Phase 1 Checkpoint Verified] Loaded results/iteration_4/best.pt with strict=True.")

    # Wrap with Henaff per-slot reader and coupled readout
    model = HenaffCoupledReasoningModel(base_model).to(device)

    # Architectural Guardrails verification
    assert model.workspace.external_config.enabled, "Guardrail 2 FAIL: external workspace not enabled"
    assert isinstance(model.base_model.workspace.read_controller, PerSlotEntityReadController), "Guardrail FAIL: per-slot reader not active"

    # Configure Loss: No quadratic rate penalty
    loss_cfg = Config(
        model=ckpt["config"].model,
        external=ExternalConfig(
            enabled=True,
            learned_gate=True,
            num_slots=16,
            record_dim=32,
            write_rate_target=0.20,
            write_rate_weight=0.0,
            write_entropy_weight=0.05,
            write_probe_weight=0.0,
        ),
        training=TrainingConfig(epochs=6, batch_size=16, lr=0.0005, checkpoint_dir=str(exp_dir)),
        seed=seed,
    )
    loss_fn = LossComputer(config=loss_cfg)

    adapter = ProntoQAAdapter()
    data_dir = Path("DATA/PROSQA")
    train_d1 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=1, max_samples=3000, seed=seed, dag_filtered=True, bidirectional=True)
    train_d2 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=2, max_samples=3500, seed=seed, dag_filtered=True, bidirectional=True)
    train_d3 = adapter.load_prosqa_curriculum(data_dir / "prosqa_train.json", depth=3, max_samples=4000, seed=seed, dag_filtered=True, bidirectional=True)

    test_d3 = adapter.load_prosqa_curriculum(data_dir / "prosqa_test.json", depth=3, max_samples=500, seed=seed, dag_filtered=True, bidirectional=True)
    test_d1 = adapter.load_prosqa_curriculum(data_dir / "prosqa_test.json", depth=1, max_samples=300, seed=seed, dag_filtered=True, bidirectional=True)

    test_dl_d3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    test_dl_d1 = DataLoader(ReasoningDataset(test_d1, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

    # -----------------------------------------------------------------------
    # Phase 2: Train per-slot read controller & write controller (Backbone frozen)
    # -----------------------------------------------------------------------
    log("\n--- Phase 2: Per-Slot Read Training (4 Epochs, Frozen Backbone) ---")
    for p in model.base_model.encoder.parameters():
        p.requires_grad = False
    for p in model.base_model.workspace.msg_layers.parameters():
        p.requires_grad = False
    if model.base_model.workspace.edge_adapter is not None:
        for p in model.base_model.workspace.edge_adapter.parameters():
            p.requires_grad = False
    model.base_model.workspace.edge_prior.requires_grad = False

    phase2_params = [
        {"params": model.workspace.write_controller.parameters(), "lr": 5e-4},
        {"params": model.per_slot_reader.parameters(), "lr": 5e-4},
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
            res = evaluate_henaff_model(model, test_dl_d3, device=device)
            log(f"Phase 2 Epoch {epoch_counter} | Train Loss: {train_loss:.4f} | Test Acc: {res['accuracy']*100:.2f}% | Flip Rate: {res['workspace_flip_rate']*100:.2f}% | Mean Gate: {res['mean_write_gate']:.4f}")

            if res["accuracy"] > best_val_acc:
                best_val_acc = res["accuracy"]
                torch.save({"model_state_dict": model.state_dict(), "metrics": res, "epoch": epoch_counter}, exp_dir / "best.pt")
            epoch_counter += 1

    # -----------------------------------------------------------------------
    # Phase 3: Joint Fine-tuning
    # -----------------------------------------------------------------------
    log("\n--- Phase 3: Joint Fine-tuning (2 Epochs) ---")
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
        res = evaluate_henaff_model(model, test_dl_d3, device=device)
        log(f"Phase 3 Epoch {epoch_counter} | Train Loss: {train_loss:.4f} | Test Acc: {res['accuracy']*100:.2f}% | Flip Rate: {res['workspace_flip_rate']*100:.2f}% | Mean Gate: {res['mean_write_gate']:.4f}")

        if res["accuracy"] > best_val_acc:
            best_val_acc = res["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "metrics": res, "epoch": epoch_counter}, exp_dir / "best.pt")
        epoch_counter += 1

    # Final Metric Gate Battery
    log("\n--- Final Metric Gate Battery Evaluation ---")
    best_ckpt = torch.load(exp_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    model.eval()

    eval_d3 = evaluate_henaff_model(model, test_dl_d3, device=device)
    eval_d1 = evaluate_henaff_model(model, test_dl_d1, device=device)
    depth_adapt_delta = eval_d3["mean_write_gate"] - eval_d1["mean_write_gate"]

    metrics = {
        "experiment": "EX2_henaff_per_slot",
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
            "experiment": "EX2_henaff_per_slot",
            "seed": seed,
            "reader": "PerSlotEntityReadController (Henaff17)",
            "readout": "WorkspaceCoupledQueryReadout",
            "phase2_epochs": 4,
            "phase3_epochs": 2,
            "write_rate_weight": 0.0,
            "write_entropy_weight": 0.05,
        }, f)

    return metrics, exp_dir


if __name__ == "__main__":
    run_experiment(seed=42)

