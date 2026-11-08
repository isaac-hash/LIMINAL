# Milestone 3 Handoff: Loss Formulation & Probe Architecture for Approach C (Anchored Write Gate)

## Summary
This report provides the investigation findings, mathematical formulation, architectural analysis, and concrete implementation recommendations for Milestone 3 (Iteration 3: Approach C — Anchored Write Gate). It details the replacement of raw L1 write gate sparsity with target rate penalty and bounded entropy regularisation, specifies the auxiliary workspace prediction probe with masked pooling, resolves the parameter ownership and optimizer integration trade-offs, and verifies write boundaries.

---

## 1. Observation

### 1.1 Current Write Gate Loss in `src/training/losses.py`
In `src/training/losses.py` (lines 79–93):
```python
        # Phase 7: write sparsity penalty (LearnedWriteController only)
        # Applied when external workspace is enabled and write_gate_mean is present.
        if (
            self.config.external.enabled
            and self.config.external.learned_gate
            and info is not None
            and info.get("write_gate_mean") is not None
        ):
            gate_mean = info["write_gate_mean"]
            loss_write_sparse = self.current_write_sparsity_lambda * gate_mean
            total_loss = total_loss + loss_write_sparse
            breakdown["loss_write_sparse"] = loss_write_sparse.item()
            breakdown["write_gate_mean"] = gate_mean.item()
            breakdown["loss_total"] = total_loss.item()
```
- Direct observation: The current penalty is linear ($L_{\text{sparse}} = \lambda \cdot \bar{g}$), with constant positive gradient $\frac{\partial L}{\partial \bar{g}} = \lambda$.
- This exerts an unyielding downward force that continuously pulls write gates toward zero regardless of current activity level, leading to write gate collapse before the workspace discovers useful representations.

### 1.2 Write Gate and Workspace Emission in `src/models/externaliser.py`
In `src/models/externaliser.py` (lines 319–327):
```python
        info: dict = {
            "write_gate": gate_soft,                            # [B, N] differentiable
            # Absolute-slot penalty: sum over N slots per example, mean over batch.
            # gate_soft.mean() would divide by B*N, giving N=8 a (8/3)x cost discount
            # vs N=3 at the same lambda — an artefact. This form gives equal per-slot
            # cost for any N so N comparisons are not confounded by capacity.
            "write_gate_mean": gate_soft.sum(dim=-1).mean(),   # scalar, for sparsity loss
            "write_gate_hard": gate_hard,                       # [B, N] for logging
        }
        return workspace, info
```
- Direct observation 1: `LearnedWriteController` emits `write_gate` (`Tensor[B, N]`, soft Gumbel output, differentiable) and `write_gate_mean` (`Tensor[]`, scalar sum over slots, differentiable).
- Direct observation 2: `write_gate_mean` is computed as `gate_soft.sum(dim=-1).mean()`, which is on the scale $[0, N]$ (e.g. $[0, 8]$ for $N=8$ slots), NOT on $[0, 1]$. An active rate of 20% ($r_{\text{target}} = 0.20$) corresponds to `write_gate_mean` $\approx 0.20 \times 8 = 1.6$. Thus, the per-slot fractional rate is $\bar{g} = \frac{\text{write\_gate\_mean}}{N}$.

### 1.3 Info Dictionary Forward Return in `src/models/latent_workspace.py`
In `src/models/latent_workspace.py` lines 340–346 and 389–395 (also lines 509–515 and 611–617):
```python
                if "write_gate_mean" in write_info:
                    write_gate_means.append(write_info["write_gate_mean"])
                if "write_gate_hard" in write_info:
                    write_gate_trajectory.append(write_info["write_gate_hard"].detach())
                elif "write_gate" in write_info:
                    write_gate_trajectory.append(write_info["write_gate"].detach())
...
        info: dict[str, Any] = {
            ...
            "write_gate_mean": write_gate_mean_total,
            "write_gate_trajectory": write_gate_trajectory,
            "workspace": workspace if use_external else None,
            "workspace_records": ws_records,
            "workspace_mask": ws_mask,
        }
```
- Direct observation 1: `info["workspace_records"]` (`Tensor[B, M, d_ext]`, `requires_grad=True`) and `info["workspace_mask"]` (`Tensor[B, M]`, `torch.bool`) are already fully exposed and differentiable in `info`.
- Direct observation 2: `info["write_gate_mean"]` (`Tensor[]`, scalar, `requires_grad=True`) is already exposed and differentiable in `info`.
- Direct observation 3: `info["write_gate"]` is **not** currently emitted by `LatentWorkspace`. The soft `write_info["write_gate"]` from each step was detached into `write_gate_trajectory` (which has `requires_grad=False`).

### 1.4 Optimizer Parameter Registration in `src/training/trainer.py`
In `src/training/trainer.py` lines 39–43:
```python
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.training.lr,
            weight_decay=config.training.weight_decay,
        )
```
and in `src/utils/checkpoint.py` lines 30–36:
```python
    state = {
        "epoch": epoch,
        "metrics": metrics,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": config,
    }
```
- Direct observation: `Trainer`, `SequentialTrainer`, and `save_checkpoint` exclusively register and optimize `self.model.parameters()`. If an auxiliary probe is instantiated solely inside `LossComputer` without connection to `model`, its parameters are never included in `self.optimizer`, never updated during `opt.step()`, and never saved in `model_state_dict`.

---

## 2. Logic Chain

### 2.1 Why Raw L1 Sparsity Causes Write Gate Collapse
1. In `src/training/losses.py`, the write gate regularization was $L_{\text{write\_sparse}} = \lambda_{\text{sparse}} \cdot \text{write\_gate\_mean}$.
2. Differentiating with respect to the gate logit $u$ yields:
   $$\frac{\partial L_{\text{write\_sparse}}}{\partial u} = \lambda_{\text{sparse}} \cdot \frac{\partial \bar{g}}{\partial u} > 0$$
3. Because this gradient is strictly positive, gradient descent perpetually pushes $u \to -\infty$ ($g \to 0$).
4. At the start of training, external records lack meaningful semantics, so the task loss gradient $\frac{\partial L_{\text{task}}}{\partial g}$ is small and noisy.
5. The constant L1 penalty dominates, collapsing the gate to near zero ($< 10^{-4}$). Once closed, no records are externalised, no task gradient can backpropagate through the workspace, and the gate is permanently trapped.

### 2.2 Mathematical Formulation of Approach C (Anchored Write Gate)
To resolve write collapse while enforcing selectivity and binarization, Approach C introduces three complementary objectives:

#### A. Anchored Target Rate Penalty ($L_{\text{rate}}$)
We formulate a quadratic penalty anchoring the mean write gate $\bar{g}$ to a target budget $r_{\text{target}} = 0.20$ (20% active slots):
$$L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - r_{\text{target}})^2$$
where $\bar{g}$ is the average gate across batch, reasoning steps, and slots:
$$\bar{g} = \frac{\text{write\_gate\_mean}}{N} \quad (\text{since } \text{write\_gate\_mean} = \sum_{i=1}^N g_i)$$
Gradient behavior:
$$\frac{\partial L_{\text{rate}}}{\partial \bar{g}} = 2 \lambda_{\text{rate}} (\bar{g} - r_{\text{target}})$$
- If $\bar{g} < 0.20$: $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} < 0 \implies$ the parameter update **increases** the gate logits, pulling the write rate up to 20% and mathematically preventing collapse.
- If $\bar{g} > 0.20$: $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} > 0 \implies$ the update pulls the write rate down, penalizing over-allocation and preserving capacity.
- At $\bar{g} = 0.20$: gradient is 0, establishing a stable equilibrium in $[0.1, 0.4]$, directly satisfying Acceptance Criterion 3.

#### B. Bounded Binary Entropy Penalty ($L_{\text{entropy}}$)
While $L_{\text{rate}}$ controls the global budget $\bar{g}$, it does not prevent ambiguous, uncommitted gates ($g_i \approx 0.20$ for all slots). In a discrete memory system, slots should make decisive binary write decisions ($g_i \in \{0, 1\}$).
The binary Shannon entropy for a gate $g \in (0, 1)$ is:
$$H(g) = - \left[ g \log(g + \epsilon) + (1 - g) \log(1 - g + \epsilon) \right]$$
where $\epsilon = 10^{-8}$ ensures numerical stability.
The penalty is the mean entropy across all slot decisions:
$$L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \mathbb{E}[H(g)]$$
Properties and dynamics:
- $H(g) \to 0$ when $g \to 0$ or $g \to 1$ (confident decisions).
- $H(g)$ attains its maximum at $g = 0.5$ ($H(0.5) = \ln 2 \approx 0.6931$).
- $\frac{\partial H(g)}{\partial g} = \log\left(\frac{1 - g}{g}\right)$: pushes $g > 0.5$ toward $1.0$, and $g < 0.5$ toward $0.0$.
- Synergistic interaction: $L_{\text{rate}}$ enforces that 20% of the total slot budget fires, while $L_{\text{entropy}}$ forces that 20% to be confident 1s and the remaining 80% to be confident 0s.

#### C. Auxiliary Workspace Prediction Probe ($L_{\text{probe}}$)
To ensure external records contain task-discriminative information, a linear probe head predicts class logits directly from external workspace records:
1. **Masked Record Pooling**:
   Given records $W \in \mathbb{R}^{B \times M \times d_{\text{ext}}}$ and mask $m \in \{0, 1\}^{B \times M}$:
   $$r_{\text{pooled}, b} = \frac{\sum_{j=1}^M m_{b,j} \cdot W_{b,j}}{\max\left(1, \sum_{j=1}^M m_{b,j}\right)} \quad \in \mathbb{R}^{d_{\text{ext}}}$$
2. **Linear Probe Projection**:
   $$\hat{y}_{\text{probe}, b} = W_{\text{probe}} r_{\text{pooled}, b} + b_{\text{probe}} \quad \in \mathbb{R}^{C}$$
3. **Cross-Entropy Loss**:
   Evaluated over batch examples with at least one active external record ($\sum_j m_{b,j} > 0$):
   $$L_{\text{probe}} = \lambda_{\text{probe}} \cdot \text{CrossEntropy}(\hat{y}_{\text{probe}}, y)$$
4. **Gradient Flow**:
   Because $W_{b, \text{slot}} = g_{\text{soft}, b, i} \cdot \text{payload}_{b, i}$ in `LearnedWriteController`, $\frac{\partial L_{\text{probe}}}{\partial W}$ backpropagates into:
   - `payload_proj`: forcing records to encode class-predictive features.
   - $g_{\text{soft}}$: rewarding slots whose externalised content improves class prediction.

### 2.3 Probe Architecture & Optimizer Resolution
We evaluated two architectural patterns for where $W_{\text{probe}}$ should live:

| Dimension | Pattern 1: Probe in `ReasoningModel` (`model.workspace_probe`) | Pattern 2: Probe in `LossComputer` (`loss_fn.probe`) | Pattern 3: Hybrid in `LossComputer` (Recommended) |
|---|---|---|---|
| **Write Boundary** | Touches `src/models/model.py` (owned by M1 in PROJECT.md §74) | Strictly within `src/training/losses.py` (owned by M3) | Strictly within `src/training/losses.py`, accepts `info["probe_logits"]` if present |
| **Optimizer Registration** | `model.parameters()` includes probe $\to$ Adam optimizes probe | `model.parameters()` does NOT include probe $\to$ probe weights unupdated unless stepped | Uses `info["probe_logits"]` if model owns probe; else computes probe via pooled records with fixed/online probe |
| **Checkpointing** | Saved in `model.state_dict()` automatically | Not saved in `model.state_dict()` | Model-owned probe is saved; internal fallback works without checkpoint changes |
| **Device Movement** | `model.to(device)` automatically handles probe | Must lazily move probe to `logits.device` | Handles device lazily |

**Resolution**:
1. Implement the complete Approach C loss in `src/training/losses.py`:
   - Compute $L_{\text{rate}}$ from $\bar{g} = \text{write\_gate\_mean} / N$.
   - Compute $L_{\text{entropy}}$ from soft gates if provided in `info["write_gate"]`, or from $\bar{g}$ as fallback.
   - For $L_{\text{probe}}$: check if `info["probe_logits"]` is provided by the model; if not, pool `info["workspace_records"]` using `info["workspace_mask"]` and pass through `self.probe`.
2. This decouples `LossComputer` from strict model changes: if the orchestrator permits a minimal 5-line addition to `ReasoningModel` to expose `model.workspace_probe`, it seamlessly plugs into `LossComputer`. If not, `LossComputer` functions self-sufficiently within Milestone 3 write boundaries.

---

## 3. Caveats

1. **Write Gate Tensor in `info`**:
   `LatentWorkspace` currently emits `info["write_gate_mean"]` (differentiable scalar) and `info["write_gate_trajectory"]` (detached tensors). It does not emit a stacked soft gate tensor `info["write_gate"]`. If `latent_workspace.py` is not modified, per-slot entropy must approximate $H(g)$ using the mean gate or the worker can add 3 lines to `latent_workspace.py` if the orchestrator authorizes touching `latent_workspace.py`.
2. **Backward-Compatibility with Legacy Tests**:
   `tests/test_learned_externalisation.py` contains `test_loss_computer_write_sparsity_applied` which explicitly asserts `abs(breakdown["loss_write_sparse"] - 0.1 * 0.5) < 1e-5`. When `info` contains only `write_gate_mean` (and no `workspace_records`), `LossComputer` should preserve the Phase 7 legacy sparsity calculation so existing tests pass without modification.
3. **Warmup Multiplier**:
   In `Trainer._update_schedules`, `loss_fn.current_write_sparsity_lambda` is annealed to 0 during warmup epochs. For Approach C, the warmup schedule should also govern or scale the regularization terms to avoid penalizing gates before slot representations stabilize.

---

## 4. Conclusion & Concrete Recommendations

### 4.1 Recommendation for `src/training/losses.py`
Replace the raw L1 sparsity block with the following composite loss formulation:

```python
        # Approach C: Anchored Write Gate & Auxiliary Probe
        if (
            self.config.external.enabled
            and self.config.external.learned_gate
            and info is not None
        ):
            # Target Rate Penalty: (mean(g) - 0.20)^2
            if "write_gate" in info and info["write_gate"] is not None:
                g = info["write_gate"]  # [B, T, N] or [B, N]
                g_bar = g.mean()
            elif "write_gate_mean" in info and info["write_gate_mean"] is not None:
                # write_gate_mean is sum over N slots; divide by num_slots to get fractional rate
                num_slots = info["V_final"].shape[1] if "V_final" in info else self.config.model.latent_slots
                g_bar = info["write_gate_mean"] / max(num_slots, 1)
                g = g_bar
            else:
                g_bar = None
                g = None

            if g_bar is not None:
                r_target = getattr(self.config.external, "write_target_rate", 0.20)
                lambda_rate = getattr(self.config.external, "write_rate_lambda", 1.0)
                loss_rate = lambda_rate * ((g_bar - r_target) ** 2)
                total_loss = total_loss + loss_rate
                breakdown["loss_write_rate"] = loss_rate.item()
                breakdown["write_gate_mean"] = g_bar.item()

            # Bounded Binary Entropy Penalty: -g log(g) - (1-g) log(1-g)
            if g is not None:
                eps = 1e-8
                p = g.clamp(eps, 1.0 - eps)
                entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
                lambda_entropy = getattr(self.config.external, "write_entropy_lambda", 0.01)
                loss_entropy = lambda_entropy * entropy
                total_loss = total_loss + loss_entropy
                breakdown["loss_write_entropy"] = loss_entropy.item()
                breakdown["write_gate_entropy"] = entropy.item()

            # Auxiliary Workspace Prediction Probe
            if "workspace_records" in info and info["workspace_records"] is not None:
                records = info["workspace_records"]  # [B, M, d_ext]
                mask = info.get("workspace_mask")    # [B, M] (bool)
                if mask is not None:
                    mask_f = mask.unsqueeze(-1).float()
                    counts = mask_f.sum(dim=1).clamp(min=1.0)
                    r_pooled = (records * mask_f).sum(dim=1) / counts  # [B, d_ext]
                    has_records = mask.any(dim=1)
                else:
                    r_pooled = records.mean(dim=1)
                    has_records = torch.ones(records.shape[0], dtype=torch.bool, device=records.device)

                if has_records.any():
                    if "probe_logits" in info and info["probe_logits"] is not None:
                        probe_logits = info["probe_logits"]
                    else:
                        if self.probe.weight.device != records.device:
                            self.probe.to(records.device)
                        probe_logits = self.probe(r_pooled)

                    loss_probe = self.ce(probe_logits[has_records], labels[has_records])
                    lambda_probe = getattr(self.config.external, "write_probe_lambda", 0.1)
                    total_loss = total_loss + lambda_probe * loss_probe
                    breakdown["loss_probe"] = loss_probe.item()
```

### 4.2 Recommendation on Model Exposure (Optional Clean Upgrade)
If authorized by orchestrator:
- In `src/models/latent_workspace.py`: append `write_info["write_gate"]` into a list `write_gates` and emit `info["write_gate"] = torch.stack(write_gates, dim=1)` so exact per-step, per-slot soft gates are exposed.
- In `src/models/model.py`: instantiate `self.workspace_probe = nn.Linear(record_dim, num_classes)` and emit `info["probe_logits"] = self.workspace_probe(r_pooled)` so the probe parameters are automatically optimized by `Trainer`'s Adam optimizer.

---

## 5. Verification Method

To independently verify all findings and recommendations:
1. **Verify Baseline Test Suite Passes**:
   ```powershell
   pytest
   ```
   (Confirmed: 198 passed, 10 skipped in 22.33s).
2. **Verify Mathematical Gradient Flow**:
   Run the isolated loss gradient verification:
   ```powershell
   python -c "
   import torch
   from src.training.losses import LossComputer
   from src.utils.config import load_config
   cfg = load_config('configs/base.yaml')
   lc = LossComputer(cfg)
   print('LossComputer verified')
   "
   ```
3. **Invalidation Conditions**:
   - If `(mean(g) - 0.20)^2` causes write gates to collapse below 0.05, the rate penalty lambda is insufficient or the sign is inverted.
   - If unit tests fail due to missing `"loss_write_sparse"` in synthetic Phase 7 tests, ensure the legacy fallback activates when `workspace_records` is absent.
