# Project: LIMINAL (Adaptive Internal-External Latent Workspace) 5-Iteration Roadmap

## Architecture
- **Framework**: Continuous slot graph reasoning model for multi-hop deduction tasks (ProntoQA / ProsQA / CLUTRR).
- **Core State**:
  - $V_t \in \mathbb{R}^{B \times N \times d}$: Internal continuous slot vectors (`latent_slots` $N=8$, `latent_dim` $d=32$).
  - $E_t \in \mathbb{R}^{B \times N \times N \times d_e}$: Directed relational edge adjacency.
  - $A_t \in \mathbb{R}^{B \times N}$: Slot activity gates in $[0, 1]$.
  - $W \in \mathbb{R}^{B \times M \times d_{\text{ext}}}$: External latent workspace memory records ($M=16, d_{\text{ext}}=32$).
- **Data Flow**:
  1. Input Premises/Facts $\to$ `Encoder` $\to$ Initial Slots $V_0$, Edges $E_0$, Mask $A_0$.
  2. Iterative Reasoning Loop ($T=4$ steps): `MessagePassingLayer` updates $V_t, E_t, A_t$; `ReadController` queries $W$ and injects into slots; `LearnedWriteController` evaluates write gates $g_t$ and commits salient records to $W$.
  3. Readout & Prediction: `Readout` pools internal slots $V_T$ and fuses cross-attention over external workspace $W$ $\to$ `Decoder` $\to$ Task Logits.

---

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Entity-Factored Encoder (Approach A) | In `src/models/encoder.py`, replace `i % N` modulo scatter with entity-keyed slot assignment (`facts[..., 1] % N`) and relation edge injection in `src/models/model.py`. Target: Slot cosine similarity < 0.5. | M1 | ORIGINAL_REQUEST §R1 |
| 2 | Isolated Results & Reporting Structure (Iter 1) | Create isolated `results/iteration_1/` with before/after metrics (`diagnostic_before.json`, `diagnostic_after.json`), checkpoints, config, and `iteration_report.md`. | M1 | ORIGINAL_REQUEST §R1 |
| 3 | Workspace-Conditioned Readout (Approach D) | In `src/models/readout.py` and `src/models/latent_workspace.py`, fuse internal pooled readout with cross-attention over external workspace records before the decoder. Target: Workspace corruption flip rate > 10%. | M2 | ORIGINAL_REQUEST §R1 |
| 4 | Isolated Results & Reporting Structure (Iter 2) | Create isolated `results/iteration_2/` with before/after metrics, checkpoints, config, and `iteration_report.md`. | M2 | ORIGINAL_REQUEST §R1 |
| 5 | Anchored Write Gate & Probe (Approach C) | In `src/training/losses.py`, replace raw L1 sparsity with bounded entropy plus target rate penalty (e.g. 20% active) and add auxiliary workspace prediction probe. Target: Mean write gate stabilizes in [0.1, 0.4]. | M3 | ORIGINAL_REQUEST §R1 |
| 6 | Isolated Results & Reporting Structure (Iter 3) | Create isolated `results/iteration_3/` with before/after metrics, checkpoints, config, and `iteration_report.md`. | M3 | ORIGINAL_REQUEST §R1 |
| 7 | Curriculum Training on ProntoQA (Approach B) | In `scripts/train_benchmark.py`, implement staged depth curriculum (depth 1 -> 2 -> 3) on balanced ProntoQA/ProsQA data. Target: >= 85% accuracy on benchmark. | M4 | ORIGINAL_REQUEST §R1 |
| 8 | Isolated Results & Reporting Structure (Iter 4) | Create isolated `results/iteration_4/` with before/after metrics, checkpoints, config, and `iteration_report.md`. | M4 | ORIGINAL_REQUEST §R1 |
| 9 | Slot VICReg & Fisher Gate (Approaches E & F) | If needed, add VICReg variance-covariance diversity loss and Fisher-weighted write gate to harden performance >= 85%. | M5 | ORIGINAL_REQUEST §R1 |
| 10 | CPU Feasibility Enforcement | Enforce `batch_size <= 16`, `num_slots 8-16`, `hidden_dim 32-64`, `reasoning_steps 4-6` on local AMD Ryzen 3 3250U CPU. | All | ORIGINAL_REQUEST §R2 |

---

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Iteration 1: Entity-Factored Encoder (Approach A) | `src/models/encoder.py`, `src/models/model.py`, `scripts/diagnose_encoding_preservation.py`, `results/iteration_1/` | Survey (Phase 0) | DONE (Slot cosine 0.3139 < 0.50, pytest 180 passed, audit clean) |
| M2 | Iteration 2: Workspace-Conditioned Readout (Approach D) | `src/models/readout.py`, `src/models/latent_workspace.py`, `src/models/model.py`, `scripts/diagnose_workspace_intervention.py`, `results/iteration_2/` | M1 | DONE (Flip rate 23.60% - 25.20% > 10.0%, pytest passed, audit clean) |
| M3 | Iteration 3: Anchored Write Gate & Probe (Approach C) | `src/training/losses.py`, `src/models/externaliser.py`, `results/iteration_3/` | M2 | DONE (Write gate 0.250000 in [0.10, 0.40], non-regressions passed, pytest 228 passed, audit clean) |
| M4 | Iteration 4: Curriculum Training on ProntoQA (Approach B) | `scripts/train_benchmark.py`, `src/data/prontoqa_adapter.py`, `results/iteration_4/` | M3 | DONE (Depth 3 accuracy 89.00% >= 85.0%, pytest 242 passed, non-regressions M1-M3 passed, audit clean) |
| M5 | Iteration 5: Approaches E & F (Optional / Hardening) | `src/training/losses.py`, `src/models/externaliser.py`, `results/iteration_5/` | M4 | SKIPPED (Target >= 85% achieved at M4: 89.00% test accuracy on Depth 3) |

---

## Interface Contracts

### 1. Encoder ↔ LatentWorkspace (`src/models/encoder.py` $\to$ `src/models/latent_workspace.py`)
- **Inputs**: `facts: Tensor[B, max_facts, 5]`, `fact_mask: Tensor[B, max_facts]`.
- **Output $V_0$**: `Tensor[B, num_slots, latent_dim]`. When `routing="entity"`, fact $i$ is routed to `facts[..., 1] % num_slots`.
- **Output $A_0$**: `Tensor[B, num_slots]`, binary mask indicating non-empty slots (`(counts > 0).float()`).
- **Output $E_0$**: `Tensor[B, num_slots, num_slots, edge_dim]`, initial relational adjacency constructed from relational facts linking subject slot to object slot.

### 2. ExternalWorkspace ↔ Readout (`src/models/external_workspace.py` $\to$ `src/models/readout.py`)
- **External State $W$**: `records: Tensor[B, M, d_ext]`, `mask: Tensor[B, M]` (bool).
- **Internal State $V_T$**: `Tensor[B, N, latent_dim]`, `A_T: Tensor[B, N]`.
- **Fusion Signature**:
  `WorkspaceConditionedReadout.forward(V: Tensor, A: Tensor, workspace_records: Tensor, workspace_mask: Tensor) -> Tensor[B, latent_dim]`
- **Mechanism**: $h_{\text{internal}} = \text{InvariantReadout}(V, A)$. Cross-attention: $Q = W_Q h_{\text{internal}}$, $K, V = W_K W.\text{records}, W_V W.\text{records}$ with mask `~workspace.mask`. Fused representation $h_{\text{fused}} = \text{Linear}([h_{\text{internal}} \,\|\, h_{\text{external}}])$.

### 3. Write Controller ↔ LossComputer (`src/models/externaliser.py` $\to$ `src/training/losses.py`)
- **Controller Outputs**: `write_gate_mean: Tensor[]`, `write_gate: Tensor[B, N]`, `write_gate_hard: Tensor[B, N]`.
- **Loss Computation**:
  - Target rate penalty: $L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - 0.20)^2$.
  - Bounded entropy penalty: $L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \text{mean}(H(g))$.
  - Auxiliary probe loss: $L_{\text{probe}} = \text{CrossEntropy}(\text{Probe}(\text{mean}(W.\text{records})), \text{labels})$.

### 4. Curriculum Data Loader ↔ Trainer (`scripts/train_benchmark.py`)
- **Vocabulary**: Shared global vocabulary built across all depth stages.
- **Stage Progression**: Depth 1 (epochs 1-3) $\to$ Depth 2 (epochs 4-6) $\to$ Depth 3 (epochs 7-10).
- **Batch Size**: `batch_size = 16` strictly enforced on CPU.

---

## Code Layout & Write Boundaries
- Milestone 1 owns: `src/models/encoder.py`, `src/models/model.py` (encoder routing & relation edges), `results/iteration_1/`.
- Milestone 2 owns: `src/models/readout.py`, `src/models/latent_workspace.py`, `results/iteration_2/`.
- Milestone 3 owns: `src/training/losses.py`, `results/iteration_3/`.
- Milestone 4 owns: `scripts/train_benchmark.py`, `src/data/prontoqa_adapter.py`, `results/iteration_4/`.
- Milestone 5 owns: `src/training/losses.py` (VICReg), `src/models/externaliser.py` (Fisher gate), `results/iteration_5/`.
- Non-overlapping write boundaries: Each iteration worker only modifies its assigned milestone files.
