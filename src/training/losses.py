from typing import Any
import torch
import torch.nn as nn
from torch import Tensor
from src.utils.config import Config


class LossComputer(nn.Module):
    """Computes total composite loss with modular loss breakdown."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.ce = nn.CrossEntropyLoss()
        self.current_write_sparsity_lambda: float = config.external.write_sparsity_lambda

        # Approach C: auxiliary workspace prediction probe
        record_dim = getattr(config.external, "record_dim", 32)
        num_classes = getattr(config.model, "num_classes", 2)
        self.probe = nn.Linear(record_dim, num_classes)

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        info: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """
        Args:
            logits: Tensor[B, num_classes] model predictions
            labels: Tensor[B] ground truth class indices
            info: dict optional dictionary of intermediate states and gates
            
        Returns:
            total_loss: scalar Tensor
            breakdown: dict mapping loss component names to float values
        """
        loss_answer = self.ce(logits, labels)
        total_loss = loss_answer

        breakdown = {
            "loss_total": loss_answer.item(),
            "loss_answer": loss_answer.item(),
        }

        # Modular hooks for Phase 2+ (Activity regularization, halt penalty, etc.)
        if self.config.activity.enabled and info is not None and "A_final" in info:
            A_final = info["A_final"]
            # L_sparsity = ||A||_1 / N
            loss_sparse = self.config.activity.sparsity_lambda * A_final.mean()
            # Entropy regularizer: -p log p to encourage binary decisions
            eps = 1e-8
            p = A_final.clamp(eps, 1.0 - eps)
            entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
            loss_entropy = self.config.activity.entropy_lambda * entropy

            total_loss = total_loss + loss_sparse + loss_entropy
            breakdown["loss_sparse"] = loss_sparse.item()
            breakdown["loss_entropy"] = loss_entropy.item()
            breakdown["loss_total"] = total_loss.item()

        # Phase 3: ponder cost — penalise using more steps than necessary
        # L_ponder = lambda_ponder * mean(n_steps)
        if self.config.resolution.enabled and info is not None and "n_steps" in info:
            n_steps = info["n_steps"]   # Tensor[B], detached from workspace
            # Re-attach gradient path via ponder_weights if present so the loss
            # actually trains the halt gate.  n_steps in info is detached for
            # logging; we compute a differentiable version from ponder_weights.
            if "ponder_weights" in info:
                pw = info["ponder_weights"]                         # [B, T]
                T_actual = pw.shape[1]
                device = pw.device
                dtype = pw.dtype
                step_idx = torch.arange(1, T_actual + 1, device=device, dtype=dtype).unsqueeze(0)
                n_steps_diff = (pw * step_idx).sum(dim=1)           # [B], differentiable
            else:
                n_steps_diff = n_steps  # fallback (detached)

            loss_ponder = self.config.resolution.ponder_lambda * n_steps_diff.mean()
            total_loss = total_loss + loss_ponder
            breakdown["loss_ponder"] = loss_ponder.item()
            breakdown["mean_steps"] = n_steps.mean().item()
            breakdown["loss_total"] = total_loss.item()

        # Approach C: Anchored Write Gate & Auxiliary Probe (Condition E)
        if (
            self.config.external.enabled
            and self.config.external.learned_gate
            and info is not None
        ):
            # Target Rate Penalty: (mean(g) - 0.20)^2
            g = None
            g_bar = None
            if "write_gate" in info and info["write_gate"] is not None:
                g = info["write_gate"]  # [B, T, N] or [B, N]
                g_bar = g.mean()
            elif "write_gate_mean" in info and info["write_gate_mean"] is not None:
                # write_gate_mean is sum over N slots; divide by num_slots to get fractional rate
                num_slots = (
                    info["V_final"].shape[1]
                    if ("V_final" in info and info["V_final"] is not None)
                    else getattr(self.config.model, "latent_slots", 8)
                )
                g_bar = info["write_gate_mean"] / max(num_slots, 1)
                g = g_bar

            if g_bar is not None:
                r_target = getattr(self.config.external, "write_rate_target", 0.20)
                lambda_rate = getattr(self.config.external, "write_rate_weight", 1.0)
                loss_rate = lambda_rate * ((g_bar - r_target) ** 2)
                total_loss = total_loss + loss_rate
                breakdown["loss_rate"] = loss_rate.item()
                breakdown["write_gate_mean"] = g_bar.item()

            if g is not None:
                eps = 1e-7
                p = g.clamp(eps, 1.0 - eps)
                h = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
                lambda_entropy = getattr(self.config.external, "write_entropy_weight", 0.01)
                loss_entropy = lambda_entropy * h.mean()
                total_loss = total_loss + loss_entropy
                breakdown["loss_entropy"] = loss_entropy.item()

            # Auxiliary Workspace Prediction Probe
            lambda_probe = getattr(self.config.external, "write_probe_weight", 0.1)
            if (
                "workspace_records" in info
                and info["workspace_records"] is not None
                and lambda_probe > 0.0
            ):
                records = info["workspace_records"]  # [B, M, d_ext]
                mask = info.get("workspace_mask")     # [B, M] (bool)
                if mask is not None:
                    mask_f = mask.unsqueeze(-1).float()
                    counts = mask_f.sum(dim=1).clamp(min=1.0)
                    r_pooled = (records * mask_f).sum(dim=1) / counts  # [B, d_ext]
                    has_records = mask.any(dim=1)
                else:
                    r_pooled = records.mean(dim=1)
                    has_records = torch.ones(records.shape[0], dtype=torch.bool, device=records.device)

                if self.probe.weight.device != records.device:
                    self.probe = self.probe.to(records.device)
                if self.probe.out_features != logits.shape[-1]:
                    self.probe = nn.Linear(records.shape[-1], logits.shape[-1]).to(records.device)

                if has_records.any():
                    probe_logits = self.probe(r_pooled)
                    loss_probe = lambda_probe * nn.functional.cross_entropy(
                        probe_logits[has_records], labels[has_records]
                    )
                else:
                    loss_probe = 0.0 * self.probe(r_pooled).sum()

                total_loss = total_loss + loss_probe
                breakdown["loss_probe"] = loss_probe.item()
            else:
                breakdown["loss_probe"] = 0.0

            # Legacy Phase 7 write sparsity penalty (if explicitly configured > 0.0)
            if (
                self.current_write_sparsity_lambda > 0.0
                and "write_gate_mean" in info
                and info["write_gate_mean"] is not None
            ):
                gate_mean = info["write_gate_mean"]
                loss_write_sparse = self.current_write_sparsity_lambda * gate_mean
                total_loss = total_loss + loss_write_sparse
                breakdown["loss_write_sparse"] = loss_write_sparse.item()

            breakdown["loss_total"] = total_loss.item()

        return total_loss, breakdown

