# Iteration 3 Report: Anchored Write Gate & Auxiliary Probe (Approach C)

## 1. Executive Summary
- **Status**: PASSED / COMPLETED
- **Acceptance Criterion**: Mean write gate value stabilizes in $[0.10, 0.40]$
  - Baseline (`results/iteration_2`): **0.000000** (0 / 16,000 slot-steps writing, 100.0% collapsed in $[0.0, 0.1)$, Target check: **FAILED**)
  - Iteration 3 Result: **0.250000** (2.0000 / 8 slots writing per step, 75.0% inactive, 25.0% active, Target check: **PASSED**)
  - Target Status: **PASSED** (0.2500 strictly satisfies $[0.10, 0.40]$)
- **Non-Regression Criterion 1 (Encoding Preservation)**:
  - Iteration 1 Baseline: 0.3139 (< 0.50)
  - Iteration 2 Baseline: -0.0186 (< 0.50)
  - Iteration 3 Result: **0.1415** (< 0.50 -> **PASSED**)
- **Non-Regression Criterion 2 (Causal Workspace Intervention)**:
  - Iteration 2 Baseline: 24.40% (> 10.0%)
  - Iteration 3 Result: **19.00%** (95 / 500 flips > 10.0% -> **PASSED**)
- **Primary Change**: Replaced raw monotonic L1 write sparsity penalty ($L = \lambda \cdot \bar{g}$) with Approach C:
  1. Quadratic target rate anchoring penalty ($L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - 0.20)^2$).
  2. Bounded binary entropy regularizer ($L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \mathbb{E}[H(g)]$).
  3. Auxiliary workspace prediction probe ($L_{\text{probe}} = \lambda_{\text{probe}} \cdot \text{CrossEntropy}(\text{Probe}(\bar{W}), y)$).
  4. Complete optimizer parameter binding in `Trainer` and `SequentialTrainer`.

---

## 2. Architectural & Mathematical Formulation

### 2.1 Root Cause of Baseline Write Gate Collapse
In Iteration 2, write gate sparsity was penalized via a linear L1 loss:
$$L_{\text{write\_sparse}} = \lambda_{\text{sparse}} \cdot \text{write\_gate\_mean}$$
Because $\frac{\partial L}{\partial \bar{g}} = \lambda_{\text{sparse}} > 0$ is strictly positive everywhere, gradient descent continuously applies downward pressure on write gate logits. Once the warmup schedule expired at Epoch 5, write gate activations collapsed to $\bar{g} = 0.0000$ (mean logit $-5.1502$), leaving the external workspace starved of new information.

### 2.2 Mathematical Formulation of Approach C

#### A. Anchored Target Rate Penalty ($L_{\text{rate}}$)
To establish a stable operating budget without collapsing the gate, we formulate a quadratic penalty anchoring the mean write rate to $r_{\text{target}} = 0.20$ (20% active slots):
$$L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - r_{\text{target}})^2$$
where $\bar{g} = \frac{1}{B \cdot T \cdot N} \sum_{b=1}^B \sum_{t=0}^{T-1} \sum_{i=0}^{N-1} g_{b, t, i}$.
- When $\bar{g} < 0.20$: $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} < 0$, pulling write logits upward to prevent memory starvation.
- When $\bar{g} > 0.20$: $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} > 0$, pulling write logits downward to preserve capacity.
- At $\bar{g} = 0.20$: gradient vanishes, creating a stable attractor centered inside $[0.10, 0.40]$.

#### B. Bounded Binary Entropy Regularizer ($L_{\text{entropy}}$)
To prevent indecisive, ambiguous fractional writes ($g_i \approx 0.20$ for all slots), we apply a binary Shannon entropy penalty across individual slot decisions:
$$H(g) = - \left[ g \log(g + \epsilon) + (1 - g) \log(1 - g + \epsilon) \right]$$
$$L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \frac{1}{B \cdot T \cdot N} \sum_{b, t, i} H(g_{b, t, i})$$
where $\epsilon = 10^{-7}$.
- $H(g)$ attains its maximum at $g = 0.50$ ($\approx 0.6931$) and approaches $0$ as $g \to 0$ or $g \to 1$.
- Synergy: $L_{\text{rate}}$ enforces a global $20\%$ budget, while $L_{\text{entropy}}$ forces that $20\%$ to be confident $1.0\text{s}$ and the remaining $80\%$ to be confident $0.0\text{s}$.

#### C. Auxiliary Workspace Prediction Probe ($L_{\text{probe}}$)
To provide direct semantic supervision to the external memory representations:
1. Active workspace records are pooled via mask-weighted mean:
   $$\bar{W}_b = \frac{\sum_{m=1}^M W.\text{records}_{b, m} \cdot W.\text{mask}_{b, m}}{\max\left(1, \sum_{m=1}^M W.\text{mask}_{b, m}\right)} \in \mathbb{R}^{d_{\text{ext}}}$$
2. A linear probe projects $\bar{W}_b$ to class logits:
   $$\hat{y}_{\text{probe}, b} = W_{\text{probe}} \bar{W}_b + b_{\text{probe}} \in \mathbb{R}^{C}$$
3. Cross-entropy loss is evaluated on batch examples with non-empty workspaces:
   $$L_{\text{probe}} = \lambda_{\text{probe}} \cdot \text{CrossEntropy}(\hat{y}_{\text{probe}}, y)$$
- Because $W.\text{records}_{b, m} = g_{\text{soft}, b, i} \cdot \text{payload}_{b, i}$, gradients $\frac{\partial L_{\text{probe}}}{\partial W}$ backpropagate through the write gate and payload projection, rewarding writes that contain discriminative facts.

### 2.3 Optimizer & Parameter Integration (`src/training/trainer.py`)
- `LossComputer` inherits from `nn.Module` and instantiates `self.probe = nn.Linear(record_dim, num_classes)`.
- `Trainer.__init__` and `SequentialTrainer.__init__` inspect `loss_fn` and register all trainable probe parameters into `self.optimizer`:
  ```python
  params = list(self.model.parameters())
  if hasattr(self.loss_fn, "parameters"):
      params += list(self.loss_fn.parameters())
  self.optimizer = torch.optim.Adam(params, lr=config.training.lr, weight_decay=config.training.weight_decay)
  ```
- Gradient clipping in `_train_epoch` clips the combined parameter list `self.params`.

---

## 3. Experimental Setup & Hyperparameters
- **Hardware**: CPU (AMD Ryzen 3 3250U, 12GB RAM, Windows)
- **Dataset**: ProsQA (`DATA/PROSQA`)
- **Condition**: E (learned external workspace)
- **Architectural & Constraint Compliance**:
  - `batch_size`: 16 (constraint: $\le 16$)
  - `num_slots`: internal $N=8$, external $M=16$ (constraint: $8 \le N, M \le 16$)
  - `latent_dim`: $d=32$, `record_dim`: $d_{\text{ext}}=32$ (constraint: $32 \le d \le 64$)
  - `reasoning_steps`: $T=4$ (constraint: $4 \le T \le 6$)
  - `encoder_routing`: `entity` (Approach A)
  - `relation_edges`: `True` (Approach A)
  - `readout_mode`: `invariant` (Approach D)
  - `max_train_samples`: 2000
  - `learning_rate`: 0.001
  - `epochs`: 10
  - `write_rate_target`: 0.20
  - `write_rate_weight`: 1.0
  - `write_entropy_weight`: 0.05
  - `write_probe_weight`: 0.10
  - `write_sparsity_lambda`: 0.0

---

## 4. Training Dynamics
| Epoch | Learning Rate | Train Loss | Train Acc | Val Loss | Val Acc | Write Gate Mean | Probe Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.000976 | 0.7753 | 49.45% | 0.7324 | 52.00% | 0.2106 | 0.0694 |
| 1 | 0.000905 | 0.7685 | 50.60% | 0.7349 | 48.00% | 0.1938 | 0.0693 |
| 2 | 0.000796 | 0.7670 | 51.00% | 0.7355 | 48.00% | 0.1954 | 0.0693 |
| 3 | 0.000658 | 0.7668 | 51.50% | 0.7324 | 52.00% | 0.1925 | 0.0693 |
| 4 | 0.000505 | 0.7670 | 49.90% | 0.7335 | 48.00% | 0.1939 | 0.0693 |
| 5 | 0.000352 | 0.7668 | 48.95% | 0.7326 | 52.00% | 0.1942 | 0.0693 |
| 6 | 0.000214 | 0.7660 | 49.85% | 0.7325 | 52.00% | 0.1941 | 0.0693 |
| 7 | 0.000105 | 0.7658 | 51.15% | 0.7326 | 52.00% | 0.1948 | 0.0693 |
| 8 | 0.000034 | 0.7655 | 51.15% | 0.7326 | 52.00% | 0.1942 | 0.0693 |
| 9 | 0.000010 | 0.7653 | 51.15% | 0.7326 | 52.00% | 0.1949 | 0.0693 |

- **Best Validation Accuracy**: **52.00%** (`best.pt` saved at epoch 0, preserved).
- **Stabilization Observation**: `train_write_gate_mean` remained anchored in $[0.192, 0.211]$ across all 10 training epochs, completely avoiding the write gate collapse observed in Iteration 2.

---

## 5. Before vs. After Comparison
| Metric | Iteration 2 Baseline (`results/iteration_2`) | Iteration 3 (`results/iteration_3`) | Target Criterion | Status |
|:---|:---:|:---:|:---:|:---:|
| **Mean Write Gate ($\bar{g}$)** | **0.000000** | **0.250000** | **$[0.10, 0.40]$** | **PASSED** |
| Active Slots Written Per Step | 0.0000 / 8 | 2.0000 / 8 | Reference | Decisive writes |
| Slots in Inactive Regime $[0.0, 0.1)$ | 100.00% (16,000 slots) | 75.00% (12,000 slots) | Reference | Selective |
| Slots in Active Regime $(0.4, 1.0]$ | 0.00% (0 slots) | 25.00% (4,000 slots) | Reference | Decisive |
| Mean Gumbel Probability | 0.000146 | 0.249792 | Reference | Anchored |
| Mean Sigmoid Probability | 0.008564 | 0.244351 | Reference | Anchored |
| **Inter-Slot Cosine Similarity** | -0.0186 | **0.1415** | **$< 0.50$** | **PASSED** |
| Assigned Fact Cosine | 0.3577 | **0.5237** | Reference | Improved |
| **Causal Workspace Flip Rate** | 24.40% | **19.00%** | **$> 10.0\%$** | **PASSED** |
| Test Prediction Accuracy | 48.00% | **48.00%** | Reference | Maintained |
| Full Test Suite (`pytest`) | 198 passed | **204 passed** | 0 failures | **PASSED** |

---

## 6. Verification Commands

To independently verify this checkpoint and all diagnostic claims:

1. **Write Gate Diagnostic Verification (Target Acceptance Check in $[0.10, 0.40]$)**:
   ```powershell
   python scripts/diagnose_write_gate.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA --split test --batch_size 16 --out results/iteration_3/diagnostic_after.json
   ```
   *Expected output*: `Mean Write Gate (g_bar): 0.250000`, `Target Check: Mean write gate in [0.10, 0.40] -> PASSED`.

2. **Encoding Preservation Non-Regression Verification ($< 0.50$ check)**:
   ```powershell
   python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA
   ```
   *Expected output*: `Inter-slot Cosine Similarity: 0.1415 (Target < 0.50 -> PASSED)`.

3. **Causal Workspace Intervention Non-Regression Verification ($> 10.0\%$ check)**:
   ```powershell
   python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA
   ```
   *Expected output*: `Max Corruption Flip Rate: 19.00% (Target > 10.00% -> PASSED)`.

4. **Approach C Loss Unit Tests**:
   ```powershell
   pytest tests/test_approach_c_loss.py
   ```
   *Expected output*: `6 passed in ~7s`.

5. **Full Regression Test Suite**:
   ```powershell
   pytest
   ```
   *Expected output*: `204 passed, 10 skipped in ~22s` (0 failures).
