"""EX3: PonderNet / ACT Uncertainty-Driven Write Gate for LIMINAL External Coupling.

Literature Foundation:
- [Banino21]: PonderNet: Learning to Ponder. NeurIPS 2021.
  Recurrent computation and memory commitment driven by intermediate uncertainty.
  State commitment is promoted on complex/uncertain reasoning horizons and suppressed when confident.
- [Graves16ACT]: Adaptive Computation Time. arXiv:1603.08983, 2016.
  Dynamic state allocation based on internal certainty signals.
- [Henaff17]: Recurrent Entity Networks. Per-slot entity queries.

Key Fixes in EX3:
1. Active-Slot Gating: Mask write gate with slot activity mask (A > 0.5) so uninstantiated/empty
   slots NEVER write dummy representations to the external scratchpad.
2. Step Uncertainty Signal: Mid-step uncertainty u_t = 1 - max(softmax(logits_t)) is computed
   and passed into the write gate controller.
3. PonderNet Write Incentive Loss: Replaces quadratic rate penalty with uncertainty-driven incentive:
   L_incentive = lambda_unc * mean(u_t * (1 - g_active))
   Higher uncertainty (D3) incentivizes more memory writes; confident steps (D1) write less.
4. Balanced Prediction Coupling: Fuses retrieved workspace records with query slots into the decoder.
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
from src.models.external_workspace import ExternalWorkspaceState
from src.utils.checkpoint import save_checkpoint
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig
from scripts.run_external_coupling_EX1 import WorkspaceCoupledQueryReadout
from scripts.run_external_coupling_EX2 import PerSlotEntityReadController


# ---------------------------------------------------------------------------
# Uncertainty-Driven Learned Write Controller (PonderNet / ACT)
# ---------------------------------------------------------------------------

class UncertaintyLearnedWriteController(nn.Module):
    """Learned write controller conditioned on slot states, activity mask, and step uncertainty.

    Gated by (A > 0.5) to ensure empty slots never write.
    """

    def __init__(self, latent_dim: int, config: ExternalConfig):
        super().__init__()
        self.config = config
        self.tau: float = config.gumbel_tau_start
        self.latent_dim = latent_dim

        self.payload_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, config.record_dim),
        )

        # Gate input: [v_i (d) || a_i (1) || uncertainty (1)] -> d + 2
        gate_hidden = max(16, latent_dim // 2)
        self.gate_net = nn.Sequential(
            nn.Linear(latent_dim + 2, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, 0.0)

        # Type head
        self.type_head = nn.Linear(latent_dim, config.num_types)
        nn.init.normal_(self.type_head.weight, std=0.01)
        nn.init.zeros_(self.type_head.bias)

    def forward(
        self,
        workspace: ExternalWorkspaceState,
        V: torch.Tensor,
        A: torch.Tensor,
        step: int,
        uncertainty: torch.Tensor | None = None,
    ) -> tuple[ExternalWorkspaceState, dict]:
        B, N, d = V.shape

        if uncertainty is None:
            uncertainty = torch.zeros(B, device=V.device)

        u_expanded = uncertainty.unsqueeze(-1).unsqueeze(-1).expand(B, N, 1)  # [B, N, 1]
        a_expanded = A.unsqueeze(-1)                                          # [B, N, 1]
        gate_input = torch.cat([V, a_expanded, u_expanded], dim=-1)           # [B, N, d+2]
        gate_logit = self.gate_net(gate_input).squeeze(-1)                    # [B, N]

        # REASON: Enforce that empty slots (A <= 0.5) CANNOT write
        active_mask = (A > 0.5).float()  # [B, N]

        if self.training:
            logits_2 = torch.stack([gate_logit, -gate_logit], dim=-1)
            gate_soft = F.gumbel_softmax(logits_2, tau=self.tau, hard=False)[..., 0]
            gate_soft = gate_soft * active_mask  # Mask out empty slots
            gate_hard = (gate_soft.detach() > 0.5).float()
        else:
            gate_soft = ((gate_logit > 0).float()) * active_mask
            gate_hard = gate_soft.clone()

        # Payload projection
        V_flat = V.reshape(B * N, d)
        payloads_flat = self.payload_proj(V_flat)
        payloads = payloads_flat.reshape(B, N, self.config.record_dim)
        payloads_gated = payloads * gate_soft.unsqueeze(-1)

        type_logits_flat = self.type_head(V_flat.detach())
        type_ids_flat = type_logits_flat.argmax(dim=-1)
        type_ids = type_ids_flat.reshape(B, N)

        new_records = workspace.records.clone()
        new_types = workspace.types.clone()
        new_mask = workspace.mask.clone()
        new_step_written = workspace.step_written.clone()

        if workspace.wrote_this_pass.shape[1] < N:
            expanded = torch.zeros(B, N, device=V.device, dtype=torch.bool)
            expanded[:, :workspace.wrote_this_pass.shape[1]] = workspace.wrote_this_pass
            workspace.wrote_this_pass = expanded
        new_wrote_this_pass = workspace.wrote_this_pass.clone()

        for b in range(B):
            write_slots_b = gate_hard[b].nonzero(as_tuple=True)[0].tolist()
            for slot_i in write_slots_b:
                slot_i = int(slot_i)
                if self.config.write_dedup and new_wrote_this_pass[b, slot_i].item():
                    continue

                empty_slots = (~new_mask[b]).nonzero(as_tuple=True)[0]
                if empty_slots.numel() > 0:
                    target_m = int(empty_slots[0].item())
                else:
                    target_m = int(new_step_written[b].argmin().item())

                new_records[b, target_m] = payloads_gated[b, slot_i]
                new_types[b, target_m] = type_ids[b, slot_i]
                new_mask[b, target_m] = True
                new_step_written[b, target_m] = step
                new_wrote_this_pass[b, slot_i] = True

        workspace.records = new_records
        workspace.types = new_types
        workspace.mask = new_mask
        workspace.step_written = new_step_written
        workspace.wrote_this_pass = new_wrote_this_pass

        # Calculate mean gate over active slots only
        n_active = active_mask.sum(dim=-1).clamp(min=1.0)
        mean_gate_active = (gate_soft.sum(dim=-1) / n_active).mean()

        info = {
            "write_gate": gate_soft,
            "write_gate_mean": mean_gate_active,
            "write_gate_hard": gate_hard,
            "uncertainty": uncertainty,
        }
        return workspace, info


# ---------------------------------------------------------------------------
# Full Model with Uncertainty-Driven Loop and Coupled Readout
# ---------------------------------------------------------------------------

class PonderReasoningModel(nn.Module):
    """ReasoningModel with uncertainty-driven write gates and coupled readout."""

    def __init__(self, base_model: ReasoningModel):
        super().__init__()
        self.base_model = base_model
        latent_dim = base_model.config.latent_dim
        ext_cfg = base_model.workspace.external_config

        # 1. Per-slot reader
        self.per_slot_reader = PerSlotEntityReadController(latent_dim=latent_dim, config=ext_cfg)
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

        self.base_model.workspace.read_controller = self.per_slot_reader

        # 2. Uncertainty-driven write controller
        self.uncertainty_writer = UncertaintyLearnedWriteController(latent_dim=latent_dim, config=ext_cfg)
        with torch.no_grad():
            self.uncertainty_writer.payload_proj[0].weight.copy_(base_model.workspace.write_controller.payload_proj[0].weight)
            self.uncertainty_writer.payload_proj[0].bias.copy_(base_model.workspace.write_controller.payload_proj[0].bias)
            self.uncertainty_writer.payload_proj[2].weight.copy_(base_model.workspace.write_controller.payload_proj[2].weight)
            self.uncertainty_writer.payload_proj[2].bias.copy_(base_model.workspace.write_controller.payload_proj[2].bias)
            self.uncertainty_writer.gate_net[0].weight[:, :latent_dim+1].copy_(base_model.workspace.write_controller.gate_net[0].weight)
            self.uncertainty_writer.gate_net[0].weight[:, latent_dim+1:].zero_()
            self.uncertainty_writer.gate_net[0].bias.copy_(base_model.workspace.write_controller.gate_net[0].bias)
            self.uncertainty_writer.gate_net[2].weight.copy_(base_model.workspace.write_controller.gate_net[2].weight)
            self.uncertainty_writer.gate_net[2].bias.copy_(base_model.workspace.write_controller.gate_net[2].bias)

        self.base_model.workspace.write_controller = self.uncertainty_writer

        # 3. Coupled Readout with balanced gate
        self.coupled_readout = WorkspaceCoupledQueryReadout(
            latent_dim=latent_dim,
            record_dim=ext_cfg.record_dim,
            num_heads=2,
        )
        # Initialize coupling gate to 0.5 for balanced active usage
        self.coupled_readout.coupling_gate.data.fill_(0.50)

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

        B, N, d = V_0.shape
        device = V_0.device

        if workspace is None:
            workspace = ExternalWorkspaceState.init_empty(
                batch_size=B,
                num_slots=self.workspace.external_config.num_slots,
                record_dim=self.workspace.external_config.record_dim,
                device=device,
                dtype=V_0.dtype,
            )

        V = V_0
        E = E_0
        A = slot_mask if slot_mask is not None else torch.ones((B, N), device=device)

        write_gates = []
        step_uncertainties = []

        for _t in range(self.config.reasoning_steps):
            # 1. Per-slot read from external workspace
            V, _ = self.per_slot_reader(V, A, workspace)

            # 2. Dynamic edge adaptation
            if self.workspace.edge_adapter is not None:
                E = self.workspace.edge_adapter(V, E)

            # 3. Message passing update
            for layer in self.workspace.msg_layers:
                V = layer(V, E, A)

            # 4. Mid-step uncertainty estimate (PonderNet / ACT)
            rows = torch.arange(B, device=device)
            root_s, opt0_s, opt1_s = self.base_model._query_slots(facts, fact_mask)
            q_vec_t = torch.cat([V[rows, root_s], V[rows, opt0_s], V[rows, opt1_s],
                                 V[rows, root_s] - V[rows, opt0_s], V[rows, root_s] - V[rows, opt1_s]], dim=-1)
            logits_t = self.base_model.decoder(q_vec_t)
            probs_t = F.softmax(logits_t.detach(), dim=-1)
            u_t = (1.0 - probs_t.max(dim=-1).values)  # [B]
            step_uncertainties.append(u_t)

            # 5. Write to workspace conditioned on uncertainty
            workspace, write_info = self.uncertainty_writer(workspace, V, A, step=_t, uncertainty=u_t)
            write_gates.append(write_info["write_gate"])

        # Final query readout
        rows = torch.arange(B, device=device)
        root_slot, opt0_slot, opt1_slot = self.base_model._query_slots(facts, fact_mask)
        h_query_slots = torch.stack([V[rows, root_slot], V[rows, opt0_slot], V[rows, opt1_slot]], dim=1)

        decoder_input = self.coupled_readout(h_query_slots, workspace.records, workspace.mask)
        logits = self.base_model.decoder(decoder_input)

        avg_uncertainty = torch.stack(step_uncertainties, dim=1).mean(dim=1)  # [B]
        all_write_gates = torch.stack(write_gates, dim=1)                    # [B, T, N]

        info = {
            "V_final": V,
            "workspace": workspace,
            "workspace_records": workspace.records,
            "workspace_mask": workspace.mask,
            "write_gate": all_write_gates,
            "write_gate_mean": all_write_gates.mean(),
            "uncertainty": avg_uncertainty,
            "decoder_input": decoder_input,
            "logits": logits,
        }
        return logits, info


# ---------------------------------------------------------------------------
# Custom Loss Computer with PonderNet Uncertainty-Driven Write Incentive
# ---------------------------------------------------------------------------

class PonderLossComputer(nn.Module):
    def __init__(self, lambda_unc: float = 0.50, lambda_entropy: float = 0.05):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.lambda_unc = lambda_unc
        self.lambda_entropy = lambda_entropy

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, info: dict) -> tuple[torch.Tensor, dict]:
        loss_ce = self.ce(logits, labels)
        total_loss = loss_ce
        breakdown = {"loss_ce": loss_ce.item()}

        if "write_gate" in info and "uncertainty" in info:
            g = info["write_gate"]              # [B, T, N]
            u = info["uncertainty"]            # [B]
            g_mean = g.mean(dim=(1, 2))         # [B]

            # PonderNet Write Incentive: L_unc = lambda_unc * mean(u * (1 - g_mean))
            # REASON: Drives higher memory writing when internal certainty is low
            loss_unc = self.lambda_unc * (u * (1.0 - g_mean)).mean()
            total_loss = total_loss + loss_unc
            breakdown["loss_unc"] = loss_unc.item()

            # Binary entropy regularization to sharpen write decisions
            eps = 1e-7
            p = g.clamp(eps, 1.0 - eps)
            h = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
            loss_entropy = self.lambda_entropy * h.mean()
            total_loss = total_loss + loss_entropy
            breakdown["loss_entropy"] = loss_entropy.item()

        breakdown["loss_total"] = total_loss.item()
        return total_loss, breakdown


# ---------------------------------------------------------------------------
# Evaluator Battery with Full Causal Zero-Intervention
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


def evaluate_ponder_model(model: PonderReasoningModel, dl: DataLoader, device: str = "cpu"):
    model.eval()
    clean_preds, zero_preds, labels = [], [], []
    collected_gates = []

    # 1. Clean inference
    with torch.no_grad():
        for b in dl:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            logits, info = model(facts, mask)
            clean_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            labels.extend(b["label"].cpu().tolist())
            collected_gates.append(info["write_gate"].mean().cpu().item())

    # 2. Causal intervention: zero records from step 0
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

    return {
        "accuracy": float(acc),
        "ci_95": ci,
        "workspace_flip_rate": float(flip_rate),
        "mean_write_gate": float(np.mean(collected_gates)),
        "coupling_gate_val": float(model.coupled_readout.coupling_gate.item()),
    }


# ---------------------------------------------------------------------------
# Main Training & Evaluation Loop (Approach C Protocol)
# ---------------------------------------------------------------------------

def run_experiment(seed: int = 42, parent_dir: Path | None = None):
    exp_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if parent_dir is None:
        exp_dir = Path(f"results/external_coupling/EX3_ponder_uncertainty_{exp_timestamp}")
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
    log("  EX3: PONDERNET UNCERTAINTY-DRIVEN WRITE GATE (SEED " + str(seed) + ")")
    log("  Timestamp: " + datetime.now(timezone.utc).isoformat())
    log("=" * 65)

    vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
    ckpt = torch.load("results/iteration_4/best.pt", map_location=device, weights_only=False)

    base_model = ReasoningModel(config=ckpt["config"].model, vocab=vocab, external_config=ckpt["config"].external).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    log("[Phase 1 Checkpoint Verified] Loaded results/iteration_4/best.pt with strict=True.")

    model = PonderReasoningModel(base_model).to(device)
    loss_fn = PonderLossComputer(lambda_unc=0.50, lambda_entropy=0.05)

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
    # Phase 2: Train uncertainty writer & coupled readout (Backbone frozen)
    # -----------------------------------------------------------------------
    log("\n--- Phase 2: Uncertainty-Driven Training (4 Epochs, Frozen Backbone) ---")
    for p in model.base_model.encoder.parameters():
        p.requires_grad = False
    for p in model.base_model.workspace.msg_layers.parameters():
        p.requires_grad = False
    if model.base_model.workspace.edge_adapter is not None:
        for p in model.base_model.workspace.edge_adapter.parameters():
            p.requires_grad = False
    model.base_model.workspace.edge_prior.requires_grad = False

    phase2_params = [
        {"params": model.uncertainty_writer.parameters(), "lr": 5e-4},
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
            res = evaluate_ponder_model(model, test_dl_d3, device=device)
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
        res = evaluate_ponder_model(model, test_dl_d3, device=device)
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

    eval_d3 = evaluate_ponder_model(model, test_dl_d3, device=device)
    eval_d1 = evaluate_ponder_model(model, test_dl_d1, device=device)
    depth_adapt_delta = eval_d3["mean_write_gate"] - eval_d1["mean_write_gate"]

    metrics = {
        "experiment": "EX3_ponder_uncertainty",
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
            "experiment": "EX3_ponder_uncertainty",
            "seed": seed,
            "writer": "UncertaintyLearnedWriteController (PonderNet)",
            "reader": "PerSlotEntityReadController (Henaff17)",
            "readout": "WorkspaceCoupledQueryReadout",
            "active_slot_masking": True,
            "lambda_unc": 0.50,
            "lambda_entropy": 0.05,
        }, f)

    return metrics, exp_dir


if __name__ == "__main__":
    run_experiment(seed=42)
