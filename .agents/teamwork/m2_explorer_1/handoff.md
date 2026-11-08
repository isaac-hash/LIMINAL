# Milestone 2 Exploration Report: Approach D — Workspace-Conditioned Readout

## 1. Observation

Direct examination of the LIMINAL codebase, empirical diagnostic execution on the Condition B checkpoint, and full regression testing yielded the following verifiable observations:

### 1.1 Baseline Causal Intervention Diagnostic (`results/prosqa_cond_B`)
- Command executed:
  ```powershell
  python scripts/diagnose_workspace_intervention.py --checkpoint results/prosqa_cond_B --data_dir DATA/PROSQA
  ```
- Output verbatim:
  ```text
  ========================================================================
    TEST 1: CAUSAL WORKSPACE INTERVENTIONS ON CONDITION B
    Checkpoint:   results\prosqa_cond_B (N_slots=8, d=32, T=4, Always-on)
    Test Samples: 500
  ========================================================================

  Intervention | Accuracy  | Flips (/500)   | Mean |ΔLogits| | Max |ΔLogits| 
  ------------------------------------------------------------------------
  clean        |  48.00%  |    0 ( 0.0%) |       0.000000 |       0.000000
  zero         |  48.00%  |    0 ( 0.0%) |       0.000023 |       0.000028
  shuffle      |  48.00%  |    0 ( 0.0%) |       0.000290 |       0.000628
  noise        |  48.00%  |    0 ( 0.0%) |       0.000054 |       0.000214
  block_read   |  48.00%  |    0 ( 0.0%) |       0.000541 |       0.001626
  ========================================================================

  Diagnostic Takeaways:
    * Clean Baseline Accuracy:               48.00%
    * Mean Logit Shift on Zeroed Workspace:  0.00002321
    * Mean Logit Shift on Blocked Read:      0.00054109
    * Mean Logit Shift on Noise Workspace:   0.00005405

    [CRITICAL DIAGNOSTIC RESULT]
    Causal workspace interventions cause EXACTLY ZERO prediction flips across all 500 test samples.
    Logit shifts are minuscule (|ΔLogits| = 0.000023), confirming that the decoder
    is effectively blind/detached from the external workspace contents in this configuration.
  ```
- Target requirement: **Workspace corruption flip rate > 10%** (i.e. > 50 flips / 500). The baseline flip rate is 0.00%.

### 1.2 Architectural Root Cause of the Disconnect
1. **`src/models/readout.py` (lines 6–34)**:
   - Contains only `InvariantReadout`:
     $$h_{\text{internal}} = \frac{\sum_{i=1}^N a_i v_i}{\sum_{i=1}^N a_i + \epsilon} \in \mathbb{R}^{B \times d}$$
   - Accepts only internal slot representations $V$ and activity gates $A$. Has no mechanism or parameters to accept external workspace records $W_{\text{records}}$.
2. **`src/models/latent_workspace.py` (lines 103, 352, 521)**:
   - In `__init__`, `self.readout = InvariantReadout()`.
   - In `_forward_graph`, `h_final = self.readout(V, A)` at reasoning step $T$.
   - Although `workspace: ExternalWorkspaceState` exists and is written to by `self.write_controller`, its state is completely discarded at readout time.
   - `info` exposes detached snapshots (`workspace_trajectory`), but does not expose the live `workspace.records` or `workspace.mask`.
3. **`src/models/model.py` (lines 251–264)**:
   - In `ReasoningModel.forward`, `h_final, info = self.workspace(...)`.
   - When `readout_mode == "invariant"`, `decoder_input = h_final`, which is passed to `self.decoder(decoder_input)`.
   - The decoder is directly dependent on `h_final`, meaning that if `h_final` ignores $W$, the decoder is architecturally blinded to $W$.
4. **`scripts/diagnose_workspace_intervention.py` (lines 64–89)**:
   - In the intervention loop, `pre_hook` is registered only on `read_ctrl`.
   - Because `read_ctrl` pre-hook creates a detached `ws_mod = ws.clone(detach=True)` and only returns it to `read_ctrl`, the local `workspace` inside `LatentWorkspace._forward_graph` is never altered.
   - Thus, even if a model had a workspace readout, hooking only `read_ctrl` would not deliver corrupted records to `readout`. The diagnostic script must be updated to hook `readout` as well.

### 1.3 Test Suite Baseline Status
- Running `pytest` on the clean workspace yields:
  `180 passed, 10 skipped, 2 warnings in 17.15s`.
- Zero failures, zero broken dependencies.

---

## 2. Logic Chain

From these observations, the reasoning progresses systematically to the Approach D architecture:

1. **Why Read Controller Injection Fails Alone**:
   - In Condition B and Condition E, external records are injected into slots via $V \leftarrow V + \sigma(\text{Linear}(R)) \odot R$ inside reasoning step $t$.
   - Over 4 message-passing steps, slots are updated by dense internal graph convolutions. The invariant mean readout $\frac{1}{N}\sum_i v_i$ averages away localized changes in $R$.
   - Because the cross-entropy loss gradients only reach $W$ through this indirect, heavily attenuated 4-step unrolled recurrent path, write gates either fail to learn salient representations or the network bypasses $W$ entirely (Obs 1.1: $| \Delta \text{Logits} | = 0.000023$).
2. **Direct Causal Coupling via Workspace-Conditioned Readout (Approach D)**:
   - Construct `WorkspaceConditionedReadout` in `src/models/readout.py`.
   - Input contract:
     - $V \in \mathbb{R}^{B \times N \times d}$, $A \in \mathbb{R}^{B \times N}$.
     - $W_{\text{records}} \in \mathbb{R}^{B \times M \times d_{\text{ext}}}$, $W_{\text{mask}} \in \mathbb{R}^{B \times M}$ (bool).
   - Mechanism:
     - Internal pooling: $h_{\text{internal}} = \text{InvariantReadout}(V, A) \in \mathbb{R}^{B \times d}$.
     - Cross-attention over external memory:
       $$Q = W_Q(h_{\text{internal}}) \in \mathbb{R}^{B \times 1 \times d}, \quad K = W_K(W_{\text{records}}) \in \mathbb{R}^{B \times M \times d}, \quad V_{\text{ext}} = W_V(W_{\text{records}}) \in \mathbb{R}^{B \times M \times d}$$
     - Attention scores with empty-slot masking:
       $$\text{scores} = \frac{Q K^T}{\sqrt{d_k}} \quad \text{masked with } -\infty \text{ where } \sim W_{\text{mask}}$$
     - Output context vector:
       $$h_{\text{external}} = \text{softmax}(\text{scores}) V_{\text{ext}} \in \mathbb{R}^{B \times d}$$
     - Representation Fusion:
       $$h_{\text{fused}} = W_{\text{fuse}} [h_{\text{internal}} \,\|\, h_{\text{external}}] + b_{\text{fuse}} \in \mathbb{R}^{B \times d}$$
3. **Fallback and Stability Guarantees**:
   - If external workspace is disabled, None, or has zero occupied slots across the batch (`has_active.any() == False`), the readout immediately returns $h_{\text{internal}}$.
   - For batch items where an individual sample has zero occupied slots, scores are clamped before softmax to prevent `NaN`s, and `torch.where` cleanly falls back to $h_{\text{internal}}[b]$.
   - This ensures 100% backward compatibility with internal-only models (Condition A).
4. **Gradient Flow & Sensitivity**:
   - Cross-entropy loss on logits flows through `Decoder` $\to h_{\text{fused}} \to W_V, W_K \to W_{\text{records}}$.
   - When external workspace records are corrupted (zeroed or perturbed by Gaussian noise $\mathcal{N}(0, 1)$), $h_{\text{external}}$ changes by $\mathcal{O}(1)$.
   - Because $h_{\text{fused}}$ feeds directly into the decoder without passing through multiple diluting message-passing steps, predictions for ambiguous or hop-dependent samples flip immediately, fulfilling the **flip rate > 10%** acceptance criterion.

---

## 3. Caveats

1. **Identity-Preserving Initialization**:
   - If $W_{\text{fuse}}$ in `Linear(2 * latent_dim, latent_dim)` is initialized with random Kaiming weights, $h_{\text{fused}}$ at step 0 of training will be a random scrambled projection of $h_{\text{internal}}$ and $h_{\text{external}}$, causing an initial dip in training accuracy.
   - Recommended initialization:
     ```python
     with torch.no_grad():
         self.fusion.weight[:, :latent_dim] = torch.eye(latent_dim)
         self.fusion.weight[:, latent_dim:] = 0.05 * torch.randn(latent_dim, record_dim)
         self.fusion.bias.zero_()
     ```
     This starts the model near $h_{\text{internal}} + \mathcal{O}(0.05) h_{\text{external}}$, preserving internal deductive accuracy while allowing non-zero gradients to pull salient information from $W$.
2. **PyTorch Hook Argument Passing**:
   - Forward pre-hooks in PyTorch inspect positional `args`.
   - In `LatentWorkspace`, `self.readout` should be called with positional arguments:
     `h_final = self.readout(V, A, ws_records, ws_mask)`.
   - This allows `diagnose_workspace_intervention.py` to intercept `args[2]` (`ws_records`) and `args[3]` (`ws_mask`) cleanly in `readout_pre_hook` without relying on keyword argument introspection.
3. **Empty Workspace Guard in Batches**:
   - If a batch has 16 samples, some samples may have written records while others wrote 0 records.
   - Applying `F.softmax` to an all-$-\infty$ slice produces `NaN`. Clamping all-empty slices to 0.0 and applying `torch.where(has_active.unsqueeze(-1), h_fused, h_internal)` guarantees zero `NaN` generation.

---

## 4. Conclusion & Worker Implementation Guide

Milestone 2 requires implementing Approach D across three model files, adapting the diagnostic script, adding unit regression tests, and executing training for `results/iteration_2/`.

### 4.1 Step 1: `src/models/readout.py`
Add `WorkspaceConditionedReadout` alongside `InvariantReadout`.

#### Exact Before / After Snippet
**Target File**: `src/models/readout.py`

**Before**:
```python
import torch
import torch.nn as nn
from torch import Tensor


class InvariantReadout(nn.Module):
    """Permutation-invariant aggregation of slot states.
    
    G* = sum_i (a_i * v_i) / (sum_i a_i + eps)
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, V: Tensor, A: Tensor | None = None) -> Tensor:
...
        return sum_nodes / sum_weights
```

**After**:
```python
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
       - h_fused = Linear([h_internal || h_external]) in R^[B, d] (or gated fusion)
       - Fallback: returns h_internal when workspace is absent, disabled, or empty.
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
            # Initialize fusion with identity bias on h_internal to preserve baseline stability
            with torch.no_grad():
                self.fusion.weight[:, :self.latent_dim] = torch.eye(self.latent_dim)
                self.fusion.weight[:, self.latent_dim:] = 0.05 * torch.randn(self.latent_dim, self.latent_dim)
                self.fusion.bias.zero_()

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
            return h_internal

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

        # Fallback to h_internal for any batch item with 0 active records
        if not has_active.all():
            return torch.where(has_active.unsqueeze(-1), h_fused, h_internal)
        return h_fused
```

---

### 4.2 Step 2: `src/models/latent_workspace.py`
Instantiate `WorkspaceConditionedReadout` when external is enabled, pass $(V, A, W_{\text{records}}, W_{\text{mask}})$ to `readout`, and expose `workspace_records` and `workspace_mask` in `info`.

#### Exact Before / After Snippets
**Target File**: `src/models/latent_workspace.py`

**Change 1 — Import**:
Lines 7:
```python
# BEFORE
from src.models.readout import InvariantReadout

# AFTER
from src.models.readout import InvariantReadout, WorkspaceConditionedReadout
```

**Change 2 — Readout Initialization in `__init__`**:
Lines 103:
```python
# BEFORE
            self.readout = InvariantReadout()
            # Learnable edge parameter prior
            self.edge_prior = nn.Parameter(

# AFTER
            # Approach D: WorkspaceConditionedReadout when external workspace is enabled
            ext = external_config
            if ext is not None and ext.enabled:
                self.readout = WorkspaceConditionedReadout(
                    latent_dim=config.latent_dim,
                    record_dim=ext.record_dim,
                    num_heads=getattr(ext, "read_heads", 1),
                )
            else:
                self.readout = InvariantReadout()
            # Learnable edge parameter prior
            self.edge_prior = nn.Parameter(
```

**Change 3 — Readout Call & Info Dictionary in `_forward_graph`**:
Lines 347–376:
```python
# BEFORE
        # Final activity for readout (recompute if dynamic)
        if self.activity_gate is not None:
            A = self.activity_gate(V)
        assert A is not None

        h_final = self.readout(V, A)

        # Mean write gate over all steps (for sparsity loss in Phase 7)
        write_gate_mean_total: Tensor | None = (
            torch.stack(write_gate_means).mean() if write_gate_means else None
        )

        info: dict[str, Any] = {
            "trajectory": trajectory,
            "activity_trajectory": activity_trajectory,
            "V_final": V,
            "A_final": A,
            "E_final": E,
            "h_final": h_final,
            "workspace_trajectory": workspace_trajectory,
            "read_weights_trajectory": read_weights_trajectory,
            # Phase 6
            "V_at_step": V_at_step,
            "E_at_step": E_at_step,
            "W_at_step": W_at_step,
            # Phase 7
            "write_gate_mean": write_gate_mean_total,
            "write_gate_trajectory": write_gate_trajectory,
        }
        return h_final, info

# AFTER
        # Final activity for readout (recompute if dynamic)
        if self.activity_gate is not None:
            A = self.activity_gate(V)
        assert A is not None

        # Approach D: pass workspace records and mask into readout
        ws_records = workspace.records if (use_external and workspace is not None) else None
        ws_mask = workspace.mask if (use_external and workspace is not None) else None

        if isinstance(self.readout, WorkspaceConditionedReadout):
            h_final = self.readout(V, A, ws_records, ws_mask)
        else:
            h_final = self.readout(V, A)

        # Mean write gate over all steps (for sparsity loss in Phase 7)
        write_gate_mean_total: Tensor | None = (
            torch.stack(write_gate_means).mean() if write_gate_means else None
        )

        info: dict[str, Any] = {
            "trajectory": trajectory,
            "activity_trajectory": activity_trajectory,
            "V_final": V,
            "A_final": A,
            "E_final": E,
            "h_final": h_final,
            "workspace_trajectory": workspace_trajectory,
            "read_weights_trajectory": read_weights_trajectory,
            # Phase 6
            "V_at_step": V_at_step,
            "E_at_step": E_at_step,
            "W_at_step": W_at_step,
            # Phase 7
            "write_gate_mean": write_gate_mean_total,
            "write_gate_trajectory": write_gate_trajectory,
            # Approach D: expose final workspace records and mask
            "workspace": workspace if use_external else None,
            "workspace_records": ws_records,
            "workspace_mask": ws_mask,
        }
        return h_final, info
```

**Change 4 — Adaptive ACT Readout in `_forward_graph_adaptive`**:
Lines 520–545 & info dict (lines 564–586):
```python
# BEFORE
            # Accumulate weighted readout
            h_step = self.readout(V, A_current)   # [B, d]
            h_acc = h_acc + weight.unsqueeze(-1) * h_step
...
        if not_fully_halted.any():
            remaining = (1.0 - cumulative_h).clamp(min=0.0)
            h_step = self.readout(V, A_current)
            h_acc = h_acc + (remaining * not_fully_halted.float()).unsqueeze(-1) * h_step

# AFTER
            # Accumulate weighted readout (Approach D)
            ws_records = workspace.records if (use_external and workspace is not None) else None
            ws_mask = workspace.mask if (use_external and workspace is not None) else None
            if isinstance(self.readout, WorkspaceConditionedReadout):
                h_step = self.readout(V, A_current, ws_records, ws_mask)
            else:
                h_step = self.readout(V, A_current)
            h_acc = h_acc + weight.unsqueeze(-1) * h_step
...
        if not_fully_halted.any():
            remaining = (1.0 - cumulative_h).clamp(min=0.0)
            if isinstance(self.readout, WorkspaceConditionedReadout):
                h_step = self.readout(V, A_current, ws_records, ws_mask)
            else:
                h_step = self.readout(V, A_current)
            h_acc = h_acc + (remaining * not_fully_halted.float()).unsqueeze(-1) * h_step
```
And add `"workspace": workspace if use_external else None`, `"workspace_records": ws_records`, `"workspace_mask": ws_mask` to `info` in `_forward_graph_adaptive`.

---

### 4.3 Step 3: `src/models/model.py`
Pass optional `workspace` into `forward` and route $h_{\text{fused}}$ to `Decoder`.

#### Exact Before / After Snippets
**Target File**: `src/models/model.py`

Lines 231–272:
```python
# BEFORE
    def forward(self, facts: Tensor, fact_mask: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """
        Args:
            facts: Tensor[B, max_facts, 5]
            fact_mask: Tensor[B, max_facts]

        Returns:
            logits: Tensor[B, num_classes]
            info: dict containing intermediate trajectories and states
        """
        encoded = self.encoder(facts, fact_mask, return_slot_mask=self.use_slot_mask)
        if self.use_slot_mask:
            V_0, slot_mask = encoded
        else:
            V_0, slot_mask = encoded, None

        E_0 = None
        if self.relation_edges:
            E_0 = self._build_relation_edges(facts, fact_mask, V_0.dtype)

        h_final, info = self.workspace(V_0, E_0=E_0, A_0=slot_mask)

        if self.query_readout:
            # Read the three slots the question is about: root, option A, option B.
            decoder_input = self._query_readout_vector(info["V_final"], facts, fact_mask)
        elif self.readout_mode == "flatten":
            # Preserve slot identity: concatenate the final slot states instead
            # of permuting them into a single mean vector.
            B = info["V_final"].shape[0]
            decoder_input = info["V_final"].reshape(B, -1)
        else:
            decoder_input = h_final

        logits = self.decoder(decoder_input)

# AFTER
    def forward(
        self,
        facts: Tensor,
        fact_mask: Tensor,
        workspace: ExternalWorkspaceState | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """
        Args:
            facts: Tensor[B, max_facts, 5]
            fact_mask: Tensor[B, max_facts]
            workspace: Optional ExternalWorkspaceState (Phase 5/6)

        Returns:
            logits: Tensor[B, num_classes]
            info: dict containing intermediate trajectories and states
        """
        encoded = self.encoder(facts, fact_mask, return_slot_mask=self.use_slot_mask)
        if self.use_slot_mask:
            V_0, slot_mask = encoded
        else:
            V_0, slot_mask = encoded, None

        E_0 = None
        if self.relation_edges:
            E_0 = self._build_relation_edges(facts, fact_mask, V_0.dtype)

        h_final, info = self.workspace(V_0, E_0=E_0, A_0=slot_mask, workspace=workspace)

        if self.query_readout:
            # Read the three slots the question is about: root, option A, option B.
            decoder_input = self._query_readout_vector(info["V_final"], facts, fact_mask)
        elif self.readout_mode == "flatten":
            # Preserve slot identity: concatenate the final slot states instead
            # of permuting them into a single mean vector.
            B = info["V_final"].shape[0]
            decoder_input = info["V_final"].reshape(B, -1)
        else:
            # Approach D: h_final is fused representation from WorkspaceConditionedReadout
            decoder_input = h_final

        logits = self.decoder(decoder_input)
```

---

### 4.4 Step 4: `scripts/diagnose_workspace_intervention.py`
Add CLI arguments (`--out`, `--max_samples`, `--split`), hook both `read_ctrl` and `readout`, print target check (> 10%), and export structured JSON.

#### Exact Adaptations in `scripts/diagnose_workspace_intervention.py`
1. **Hooking Readout in `evaluate_with_intervention`**:
   ```python
   read_ctrl = getattr(model.workspace, "read_controller", None)
   readout = getattr(model.workspace, "readout", None)
   ...
   # In intervened forward pass loop:
   hook_handle = None
   readout_handle = None
   if intervention_type != "clean":
       # 1. Hook read controller (intermediate reading)
       if read_ctrl is not None:
           def pre_hook(module, args):
               V, A, ws = args
               if ws is None:
                   return args
               ws_mod = ws.clone(detach=True)
               if intervention_type == "zero":
                   ws_mod.records.zero_()
                   ws_mod.mask.zero_()
               elif intervention_type == "shuffle":
                   M = ws_mod.records.size(1)
                   perm = torch.randperm(M, device=ws_mod.records.device)
                   ws_mod.records = ws_mod.records[:, perm, :]
                   ws_mod.mask = ws_mod.mask[:, perm]
                   ws_mod.types = ws_mod.types[:, perm]
               elif intervention_type == "noise":
                   ws_mod.records = torch.randn_like(ws_mod.records)
                   ws_mod.mask.fill_(True)
               return (V, A, ws_mod)
           hook_handle = read_ctrl.register_forward_pre_hook(pre_hook)

       # 2. Hook readout (Approach D: workspace-conditioned readout)
       if readout is not None and hasattr(readout, "fusion"):
           def readout_pre_hook(module, args):
               if len(args) < 4:
                   return args
               V, A, ws_rec, ws_mask = args[:4]
               if ws_rec is None or ws_mask is None:
                   return args
               rec_mod = ws_rec.clone()
               mask_mod = ws_mask.clone()
               if intervention_type == "zero":
                   rec_mod.zero_()
                   mask_mod.zero_()
               elif intervention_type == "shuffle":
                   M = rec_mod.size(1)
                   perm = torch.randperm(M, device=rec_mod.device)
                   rec_mod = rec_mod[:, perm, :]
                   mask_mod = mask_mod[:, perm]
               elif intervention_type == "noise":
                   rec_mod = torch.randn_like(rec_mod)
                   mask_mod.fill_(True)
               return (V, A, rec_mod, mask_mod) + args[4:]
           readout_handle = readout.register_forward_pre_hook(readout_pre_hook)
   ```
   And cleanly clean up both handles:
   ```python
   if hook_handle is not None:
       hook_handle.remove()
   if readout_handle is not None:
       readout_handle.remove()
   ```

2. **Target Check & JSON Export in `main()`**:
   ```python
   max_flip_rate = max(
       results["zero"]["flip_rate"],
       results["noise"]["flip_rate"],
       results["shuffle"]["flip_rate"],
   )
   target_passed = bool(max_flip_rate > 0.10)
   print("\n" + "=" * 72)
   print("Target Check (Workspace Corruption Flip Rate):")
   print(f"  * Zero Workspace Flip Rate:    {results['zero']['flip_rate']*100:.2f}%")
   print(f"  * Noise Workspace Flip Rate:   {results['noise']['flip_rate']*100:.2f}%")
   print(f"  * Shuffle Workspace Flip Rate: {results['shuffle']['flip_rate']*100:.2f}%")
   status_str = "PASSED" if target_passed else "NOT MET"
   print(f"  * Max Corruption Flip Rate:    {max_flip_rate*100:.2f}% (Target > 10.00% -> {status_str})")
   print("=" * 72)

   if args.out:
       out_path = Path(args.out)
       out_path.parent.mkdir(parents=True, exist_ok=True)
       report = {
           "checkpoint": str(ckpt_dir),
           "target_passed": target_passed,
           "max_flip_rate": max_flip_rate,
           "interventions": {
               k: {
                   "accuracy": v["accuracy"],
                   "prediction_flips": v["prediction_flips"],
                   "flip_rate": v["flip_rate"],
                   "mean_logit_shift": v["mean_logit_shift"],
                   "max_logit_shift": v["max_logit_shift"],
               }
               for k, v in results.items()
           }
       }
       with open(out_path, "w", encoding="utf-8") as f:
           json.dump(report, f, indent=2)
       print(f"Saved diagnostic report to {out_path}")
   ```

---

### 4.5 Step 5: Unit Tests (`tests/test_readout.py`)
Create a comprehensive test suite `tests/test_readout.py` covering:
1. `test_invariant_readout`: validates legacy permutation-invariant pooling.
2. `test_workspace_readout_fallback_none`: fallback when records are `None`.
3. `test_workspace_readout_fallback_empty`: fallback when mask is all `False`.
4. `test_workspace_readout_partial_empty_batch`: sample 0 empty, sample 1 active (no `NaN`s).
5. `test_workspace_readout_gradient_flow`: gradients propagate into both $V$ and $W_{\text{records}}$.
6. `test_workspace_readout_permutation_invariance`: order-invariance across slots and records.
7. `test_workspace_readout_corruption_sensitivity`: $L_2$ shift under noise perturbation.
8. `test_latent_workspace_conditioned_readout_integration`: end-to-end forward through `LatentWorkspace`.
9. `test_reasoning_model_conditioned_readout_integration`: end-to-end forward through `ReasoningModel`.

---

## 5. Verification Method

To independently verify the implementation and acceptance criteria:

### 5.1 Unit Test Suite Execution
```powershell
pytest tests/test_readout.py -v
```
*Expected*: All 9 test cases pass cleanly in < 5 seconds.

### 5.2 Full Regression Suite
```powershell
pytest
```
*Expected*: `189 passed, 10 skipped in ~17s` (0 failures).

### 5.3 Pre-Training Baseline Diagnostic Generation (`results/iteration_2/diagnostic_before.json`)
```powershell
python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_1 --data_dir DATA/PROSQA --out results/iteration_2/diagnostic_before.json
```
*Expected*: Confirms baseline flip rate is 0.00% (Target > 10.00% -> NOT MET).

### 5.4 Benchmark Training Execution (`results/iteration_2`)
```powershell
python scripts/train_benchmark.py --dataset prosqa --data_dir DATA/PROSQA --condition E --encoder_routing entity --relation_edges --batch_size 16 --latent_slots 8 --latent_dim 32 --reasoning_steps 4 --epochs 10 --lr 0.001 --max_train_samples 2000 --out results/iteration_2
```
*Expected*: Successfully converges on CPU, producing all required artifacts in `results/iteration_2/`.

### 5.5 Post-Training Diagnostic Generation & Target Check (> 10% Flip Rate)
```powershell
python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_2 --data_dir DATA/PROSQA --out results/iteration_2/diagnostic_after.json
```
*Expected output*:
```text
Target Check (Workspace Corruption Flip Rate):
  * Zero Workspace Flip Rate:    ...%
  * Noise Workspace Flip Rate:   > 10.00%
  * Max Corruption Flip Rate:    > 10.00% (Target > 10.00% -> PASSED)
```

### 5.6 Standalone Python Auditor Challenger Gate
```powershell
python -c "import json; d = json.load(open('results/iteration_2/diagnostic_after.json')); r = d['max_flip_rate']; print(f'Challenger Verified Corruption Flip Rate: {r*100:.2f}%'); assert r > 0.10, f'CHALLENGE FAILED: Flip rate {r*100:.2f}% <= 10.00%'"
```
*Expected*: Clean exit code 0 confirming flip rate strictly exceeds 10.00%.

### 5.7 Invalidation Conditions
- If `max_flip_rate <= 0.10` (10%), the Milestone 2 acceptance criterion is invalidated.
- If any test in `pytest` fails, the implementation is invalidated.
- If `h_final` or logits contain `NaN` when `workspace_mask` has zero active records, numerical stability is invalidated.
- If permutation of slots or memory records causes output divergence $\ge 10^{-5}$, invariance is invalidated.
- If any file in `results/iteration_1/` is modified or deleted, artifact preservation is invalidated.
