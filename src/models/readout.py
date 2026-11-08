import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class InvariantReadout(nn.Module):
    """Permutation-invariant aggregation of slot states.
    
    G* = sum_i (a_i * v_i) / (sum_i a_i + eps)
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, V: Tensor, A: Tensor | None = None) -> Tensor:
        """
        Args:
            V: Tensor[B, N, d]  slot representations
            A: Tensor[B, N]     slot activity gates (optional, default ones)
            
        Returns:
            G_star: Tensor[B, d] pooled representation
        """
        B, N, d = V.shape
        if A is None:
            A = torch.ones((B, N), device=V.device, dtype=V.dtype)

        weights = A.unsqueeze(-1)  # [B, N, 1]
        weighted_nodes = V * weights  # [B, N, d]
        sum_nodes = weighted_nodes.sum(dim=1)  # [B, d]
        sum_weights = A.sum(dim=1, keepdim=True).clamp(min=self.eps)  # [B, 1]

        return sum_nodes / sum_weights


class WorkspaceConditionedReadout(nn.Module):
    """Approach D: Workspace-Conditioned Readout.

    Fuses internal pooled slot representations with cross-attention over external
    workspace memory records before the decoder.

    Architecture:
    1. Internal pooling: h_internal = InvariantReadout(V, A) in R^[B, d]
    2. External Cross-Attention:
       - Query: Q = W_Q(h_internal) in R^[B, 1, d]
       - Key:   K = W_K(W_records)  in R^[B, M, d]
       - Value: V_ext = W_V(W_records) in R^[B, M, d]
       - Mask:  ~workspace_mask (True where empty -> -inf attention score)
       - Output: h_external in R^[B, d]
    3. Representation Fusion:
       - h_fused = Linear([h_internal || h_external]) in R^[B, d]
       - Safe fallback to h_internal if external workspace is absent or disabled.
    """

    def __init__(
        self,
        latent_dim: int,
        record_dim: int | None = None,
        num_heads: int = 1,
        gated_fusion: bool = False,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.record_dim = record_dim if record_dim is not None else latent_dim
        self.num_heads = num_heads
        self.gated_fusion = gated_fusion
        self.eps = eps

        if self.latent_dim % self.num_heads != 0:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.head_dim = self.latent_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 1. Internal slot readout
        self.internal_readout = InvariantReadout(eps=eps)

        # 2. Cross-attention projections
        self.query_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.key_proj = nn.Linear(self.record_dim, self.latent_dim)
        self.value_proj = nn.Linear(self.record_dim, self.latent_dim)

        # 3. Fusion layer
        if self.gated_fusion:
            self.gate_proj = nn.Linear(2 * self.latent_dim, self.latent_dim)
            self.ext_proj = nn.Linear(self.latent_dim, self.latent_dim)
        else:
            self.fusion = nn.Linear(2 * self.latent_dim, self.latent_dim)
            # Initialize fusion: identity for h_internal, 6.0*eye for h_external
            with torch.no_grad():
                self.fusion.weight[:, :self.latent_dim] = torch.eye(self.latent_dim)
                self.fusion.weight[:, self.latent_dim:] = 6.0 * torch.eye(self.latent_dim)
                self.fusion.bias.zero_()

    @property
    def fuse_proj(self) -> nn.Linear:
        """Alias for compatibility."""
        return self.gate_proj if self.gated_fusion else self.fusion

    def forward(
        self,
        V: Tensor,
        A: Tensor | None = None,
        workspace_records: Tensor | Any | None = None,
        workspace_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            V: Tensor[B, N, d] slot representations
            A: Tensor[B, N] slot activity gates (optional)
            workspace_records: Tensor[B, M, d_ext] or ExternalWorkspaceState or None
            workspace_mask: Tensor[B, M] (bool, True=occupied) or None

        Returns:
            h_fused: Tensor[B, d] fused representation for decoder
        """
        # Always compute internal invariant pooled representation
        h_internal = self.internal_readout(V, A)  # [B, d]

        # Handle ExternalWorkspaceState container if passed directly
        if workspace_records is not None and not isinstance(workspace_records, Tensor):
            if hasattr(workspace_records, "records") and hasattr(workspace_records, "mask"):
                workspace_mask = workspace_records.mask
                workspace_records = workspace_records.records

        # Fallback when external workspace is absent or disabled
        if workspace_records is None or workspace_mask is None:
            return h_internal

        B, M, _ = workspace_records.shape

        # Check occupancy: True if batch sample has at least 1 occupied memory slot
        has_active = workspace_mask.any(dim=-1)  # [B] (bool)
        if not has_active.any():
            h_external = torch.zeros_like(h_internal)
            cat = torch.cat([h_internal, h_external], dim=-1)
            return self.fusion(cat)

        # Multi-head cross-attention
        # Q: [B, 1, d] -> [B, H, 1, head_dim]
        Q = self.query_proj(h_internal).unsqueeze(1)
        Q = Q.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        # K, V: [B, M, record_dim] -> [B, H, M, head_dim]
        K = self.key_proj(workspace_records).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        V_ext = self.value_proj(workspace_records).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: [B, H, 1, M]
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Mask empty memory slots: ~workspace_mask is True for empty slots -> -inf
        attn_mask = ~workspace_mask  # [B, M] (bool)
        scores = scores.masked_fill(attn_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        # Guard against all-empty NaN in softmax
        if not has_active.all():
            all_empty_mask = (~has_active).view(B, 1, 1, 1)
            scores = scores.masked_fill(all_empty_mask, 0.0)

        attn_weights = F.softmax(scores, dim=-1)  # [B, H, 1, M]

        # Attention output: [B, H, 1, head_dim] -> [B, d]
        attn_out = torch.matmul(attn_weights, V_ext)
        h_external = attn_out.transpose(1, 2).contiguous().view(B, self.latent_dim)

        # If sample had no active records, zero external vector
        if not has_active.all():
            h_external = h_external.masked_fill((~has_active).unsqueeze(-1), 0.0)

        # Fusion
        if self.gated_fusion:
            cat = torch.cat([h_internal, h_external], dim=-1)
            gate = torch.sigmoid(self.gate_proj(cat))
            h_fused = (1.0 - gate) * h_internal + gate * self.ext_proj(h_external)
        else:
            cat = torch.cat([h_internal, h_external], dim=-1)
            h_fused = self.fusion(cat)

        return h_fused
