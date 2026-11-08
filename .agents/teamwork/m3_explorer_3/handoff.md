# Milestone 3 Diagnostic & Baseline Handoff Report: Anchored Write Gate (Approach C)

## 1. Observation

### 1.1 Baseline Write Gate Collapse on `results/iteration_2/best.pt`
- **Checkpoint**: `results/iteration_2/best.pt` (epoch 9, validation accuracy: 52.00%, validation loss: 0.692496).
- **Inspection command**:
  ```powershell
  python scripts/diagnose_write_gate.py --checkpoint results/iteration_2 --data_dir DATA/PROSQA --split test --max_samples 500 --out results/iteration_3/diagnostic_before.json
  ```
- **Observed output**:
  ```
  ========================================================================
    TEST 3: WRITE GATE DIAGNOSTICS & ACCEPTANCE CHECK
    Checkpoint:   results\iteration_2 (N=8, T=4)
    Dataset:      DATA\PROSQA\prosqa_test.json (500 samples)
    Target Range: [0.10, 0.40]
  ========================================================================

  Write Gate Summary:
    * Mean Write Gate (g_bar):         0.000000
    * Mean Slots Written Per Step:     0.0000 / 8
    * Std Dev of Write Gate:           0.000000
    * Min / Max Write Gate:            0.0000 / 0.0000
    * Task Prediction Accuracy:        48.00%

  Distribution Breakdown (16000 gate evaluations):
    * Inactive / Low  [0.0, 0.1):  100.00% (16000 slots)
    * Target Regime   [0.1, 0.4]:    0.00% (0 slots)
    * High / Saturate (0.4, 1.0]:    0.00% (0 slots)

  Per-Step Write Gate Progression:
    * step_0: 0.000000
    * step_1: 0.000000
    * step_2: 0.000000
    * step_3: 0.000000

  Continuous Probability Metrics:
    * Mean Gate Logit:                 -5.1502 (std: 0.8657)
    * Mean Gumbel Probability:         0.000146 (std: 0.000235)
    * Mean Sigmoid Probability:        0.008564 (std: 0.008181)
  ========================================================================
  Target Check: Mean write gate in [0.10, 0.40] -> FAILED
  ========================================================================
  ```
- **Checkpoint file saved**: `results/iteration_3/diagnostic_before.json` contains full JSON metrics.

### 1.2 Underlying Root Cause in Loss Function
- In `src/training/losses.py`, lines 79-93:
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
- In `results/iteration_2/metrics.json`:
  - Epochs 0-4 (during `write_sparsity_warmup_epochs = 5`): `train_loss_write_sparse = 0.0`, `train_write_gate_mean` was 3.62, 3.06, 2.05, 1.72, 1.91 (sum over 8 slots; average per-slot rate was 21% - 45%).
  - Epoch 5 (warmup ends, linear L1 penalty begins): `train_write_gate_mean` drops to 0.2017 (2.5% active rate).
  - Epoch 6: `train_write_gate_mean` collapses to 0.0083 (0.1% active rate).
  - Epoch 9: `train_write_gate_mean` collapses to 0.0028.
  - The linear L1 loss applies strictly monotonic downward pressure on write logits without any anchoring target, causing gate saturation at negative infinity (observed mean logit: -5.1502).

### 1.3 Non-Regression Verification on `results/iteration_2/best.pt`
- **Slot Cosine Similarity** (`scripts/diagnose_encoding_preservation.py`):
  - Command: `python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_2 --data_dir DATA/PROSQA --max_samples 100`
  - Output: Inter-slot cosine similarity at $N=8$ is **`-0.0186`** (< 0.50 -> **PASSED**). Assigned Fact Cosine: 0.3577. Active Slot Ratio: 100.0%.
- **Causal Workspace Corruption Flip Rate** (`scripts/diagnose_workspace_intervention.py`):
  - Command: `python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_2 --data_dir DATA/PROSQA --max_samples 500`
  - Output: Noise workspace flip rate is **`22.00%`** (110 / 500 flips > 10.0% -> **PASSED**). Mean logit shift: 0.067346, Max shift: 0.296167. Clean accuracy: 48.00%.
- **Regression Test Suite** (`pytest`):
  - Command: `pytest`
  - Output: **`198 passed, 10 skipped, 0 failures`** in 23.66s.

---

## 2. Logic Chain

1. **Target Acceptance Criterion Definition**:
   - The milestone target requires: "Mean write gate value stabilizes in [0.1, 0.4]".
   - In LIMINAL continuous slot reasoning ($N=8$ latent slots, $T=4$ reasoning steps), each slot $i$ at step $t$ produces a write gate $g_{b, t, i} \in [0, 1]$.
   - The mean write gate value is $\bar{g} = \frac{1}{B \cdot T \cdot N} \sum_{b=1}^B \sum_{t=0}^{T-1} \sum_{i=0}^{N-1} g_{b, t, i}$.
   - The target interval $[0.10, 0.40]$ corresponds to 10% to 40% active writing across all slots and steps, centered at the design target of 20% active writes ($\bar{g}^* = 0.20$).

2. **Baseline Status Evaluation**:
   - As observed in §1.1, evaluating `results/iteration_2/best.pt` across all 500 test samples of `DATA/PROSQA/prosqa_test.json` yields $\bar{g}_{\text{hard}} = 0.0000$ and continuous probabilities $\bar{g}_{\text{prob}} = 0.000146$ (2-class Gumbel limit) / $0.008564$ (sigmoid).
   - 100.0% of the 16,000 evaluated slot-steps fall into the inactive regime $[0.0, 0.1)$.
   - 0.0% fall into the target regime $[0.1, 0.4]$.
   - Therefore, the baseline model conclusively fails the Iteration 3 target check ($\bar{g} = 0.0000 \notin [0.10, 0.40]$).

3. **Mechanism of Failure**:
   - As observed in §1.2, `LossComputer` in `src/training/losses.py` currently implements raw linear L1 sparsity: $L_{\text{write\_sparse}} = \lambda_{\text{write}} \cdot \bar{g}$.
   - Because the derivative $\frac{\partial L}{\partial \bar{g}} = \lambda_{\text{write}} > 0$ is strictly positive everywhere, the gradient constantly pushes the gate logits to $-\infty$. Once warmup expires, the gate is crushed to zero.
   - The model in Iteration 2 relied solely on initial random unwritten workspace states, which still provided random signals for readout cross-attention (explaining the 22% flip rate under noise), but the write controller completely ceased writing new records.

4. **Required Implementation for Iteration 3 (Approach C)**:
   - In `src/training/losses.py`:
     1. **Target Rate Penalty**:
        Replace raw L1 penalty with quadratic target rate anchoring:
        $$L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - 0.20)^2$$
        where $\bar{g} = \frac{1}{B \cdot N} \sum_{b, i} g_{b, i}$ (or across reasoning steps).
        - When $\bar{g} < 0.20$, the gradient drives $\bar{g}$ upward.
        - When $\bar{g} > 0.20$, the gradient drives $\bar{g}$ downward.
        - Minimum loss occurs precisely at $\bar{g} = 0.20 \in [0.10, 0.40]$.
     2. **Bounded Entropy Penalty**:
        To prevent the trivial solution of all slots having $g_i = 0.20$ without making discrete choices, add a bounded binary entropy penalty:
        $$H(g) = - [g \ln g + (1-g) \ln (1-g)]$$
        $$L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \text{mean}(H(g))$$
        This forces individual slots to be confident and decisive ($g \to 0$ or $g \to 1$) while the target rate penalty ensures the average active fraction is 20%.
     3. **Auxiliary Workspace Prediction Probe**:
        Add an auxiliary probe head:
        $$h_{\text{probe}} = \text{Probe}(\text{mean}(W.\text{records})) \in \mathbb{R}^{B \times C}$$
        $$L_{\text{probe}} = \lambda_{\text{probe}} \cdot \text{CrossEntropy}(h_{\text{probe}}, \text{labels})$$
        This gives a direct task supervision gradient flowing backwards into $W.\text{records}$ and payload projection through the write gate, compelling the write controller to commit semantically discriminative facts rather than collapsing.

5. **Diagnostic Script Specification**:
   - Diagnostic script `scripts/diagnose_write_gate.py` was constructed to evaluate both discrete hard gates and continuous probabilities, reporting:
     - Global mean $\bar{g}$, std dev, min, max.
     - Mean slots written per step ($\bar{g} \cdot N$).
     - Bin distribution: $[0.0, 0.1)$, $[0.1, 0.4]$, $(0.4, 1.0]$.
     - Per-step progression ($t=0, 1, 2, 3$).
     - Pass/fail check: $0.10 \le \bar{g} \le 0.40$.
     - Output JSON saved to `results/iteration_3/diagnostic_before.json`.

---

## 3. Caveats

1. **Inference vs Training Mode Gate Definitions**:
   In `src/models/externaliser.py` line 266, when `model.eval()` is set, `gate_soft = (gate_logit > 0).float()`. This is deterministic $\{0, 1\}$ hard thresholding. Both hard decisions and continuous sigmoid probabilities were logged: both are $< 0.01$ on `results/iteration_2`, confirming collapse under either interpretation. Downstream evaluations should track both.
2. **CPU Feasibility & Training Horizon**:
   Training ProsQA Condition E on local CPU (AMD Ryzen 3 3250U) takes ~3-4 minutes for 10 epochs at `batch_size = 16`, `max_train_samples = 2000`. This constraint remains strictly satisfied.
3. **Probe Scope**:
   The auxiliary prediction probe $L_{\text{probe}}$ must only evaluate active workspace records (masking unpopulated slots) or average over non-empty memory slots to avoid diluting probe gradients.

---

## 4. Conclusion

1. **Baseline Measurement**:
   `results/iteration_2/best.pt` has an empirical mean write gate of **`0.0000`** (0 / 16,000 slot-writes fired across all 500 ProsQA test samples). The baseline **FAILS** the acceptance target $[0.10, 0.40]$.
2. **Root Cause Confirmed**:
   Monotonic linear L1 sparsity loss in `src/training/losses.py` monotonically penalizes write gate activations without a lower anchor, pushing gate logits to an average of `-5.1502` and extinguishing all external memory writing by epoch 6.
3. **Diagnostic Infrastructure Ready**:
   `scripts/diagnose_write_gate.py` is implemented, verified, and operational. Baseline metrics are preserved in `results/iteration_3/diagnostic_before.json`.
4. **Non-Regression Targets Established**:
   All prior milestone criteria remain verified and passing on the baseline:
   - Slot cosine similarity: `-0.0186` (Target < 0.50 -> PASSED)
   - Causal workspace corruption flip rate: `22.00%` (Target > 10.0% -> PASSED)
   - Regression test suite: 198 passed, 0 failures (PASSED)

---

## 5. Verification Method

### 5.1 Re-run Write Gate Diagnostic
```powershell
python scripts/diagnose_write_gate.py `
    --checkpoint results/iteration_2 `
    --data_dir DATA/PROSQA `
    --split test `
    --max_samples 500 `
    --out results/iteration_3/diagnostic_before.json
```
- **Verification condition**: Confirm that output reports `Mean Write Gate (g_bar): 0.000000`, `fraction_low_0_to_01: 100.00%`, and `Target Check: FAILED`.

### 5.2 Verify Non-Regression 1 (Encoding Preservation)
```powershell
python scripts/diagnose_encoding_preservation.py `
    --checkpoint results/iteration_2 `
    --data_dir DATA/PROSQA `
    --max_samples 100
```
- **Verification condition**: Inter-slot cosine similarity at $N=8$ must be $< 0.50$ (observed: `-0.0186`).

### 5.3 Verify Non-Regression 2 (Causal Workspace Intervention)
```powershell
python scripts/diagnose_workspace_intervention.py `
    --checkpoint results/iteration_2 `
    --data_dir DATA/PROSQA `
    --max_samples 500
```
- **Verification condition**: Max corruption flip rate must be $> 10.0\%$ (observed: `22.00%`).

### 5.4 Verify Full Test Suite
```powershell
pytest
```
- **Verification condition**: 198 passed, 10 skipped, 0 failures.
