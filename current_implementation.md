# LIMINAL Architecture & Implementation Report

**Project**: LIMINAL — Adaptive Internal-External Latent Workspace  
**Generated via**: `codebase-map` skill (`scripts/map_codebase.py`)  
**Scope**: 274 files, ~20.8M tokens across code, configurations, benchmark data, and results.  
**Core Thesis**: *"Don't just use latent space to represent the answer. Make the latent space itself the place where the computation happens."*

---

## 1. System Topology & Architectural Flow

LIMINAL replaces token-level autoregressive reasoning with iterative continuous latent message-passing over structured slot graphs, augmented by an optional external latent scratchpad:

```mermaid
flowchart TD
    subgraph Input["Input Layer"]
        Raw["Input Facts: (type, entity, key, val, op)"] --> Enc["Encoder (src/models/encoder.py)"]
        Enc -->|Scatter / Modulo Pooling| V0["Initial Slot Vectors V_0 (B, N, d)"]
    end

    subgraph Workspace["Latent Workspace Core (src/models/latent_workspace.py)"]
        direction TB
        V0 --> LoopStart["Reasoning Step t = 0 .. T-1"]
        
        subgraph Step["Iterative Reasoning Step t"]
            RC["ReadController (src/models/reader.py)"] -->|Cross-Attention Read| V_read["Injected Slots V"]
            V_read --> EA["EdgeAdapter (src/models/relationships.py)"]
            EA -->|Dynamic E_t| AG["ActivityGate (src/models/activity.py)"]
            AG -->|Slot Gates A_t| MP["MessagePassingLayers (src/models/message_passing.py)"]
            MP -->|Relational GNN Update| V_next["Updated Slots V_{t+1}"]
            V_next --> WC["WriteController (src/models/externaliser.py)"]
        end

        LoopStart --> Step
        WC -->|Write Top-K / Gumbel| ExtState["ExternalWorkspaceState (src/models/external_workspace.py)"]
        ExtState -.->|Carried to t+1| RC
    end

    subgraph Readout["Output Layer"]
        V_next --> ReadoutModule["InvariantReadout (src/models/readout.py)"]
        ReadoutModule --> Pooled["Global Latent Vector h_final (B, d)"]
        Pooled --> Dec["Decoder Head (src/models/decoder.py)"]
        Dec --> Logits["Task Logits (B, num_classes)"]
    end
```

---

## 2. Codebase Structure & Directory Hierarchy

```
LIMINAL/
├── src/                          # Core architecture library (41 files, ~78k tokens)
│   ├── models/                   # Neural network modules (15 files)
│   ├── data/                     # Ingestion, adapters & synthetic generators (10 files)
│   ├── evaluation/               # Metrics, causal interventions & analysis (7 files)
│   ├── training/                 # Loss functions, trainer loops & scheduling (4 files)
│   └── utils/                    # Config dataclasses, checkpoints, hardware info (4 files)
├── scripts/                      # Operational pipelines, evaluations & diagnostics (23 files)
├── tests/                        # Automated unit & regression test suite (11 files)
├── configs/                      # Modular YAML configuration hierarchy (27 files)
│   ├── experiments/              # Experiment-specific parameter sweeps (18 files)
│   └── baselines/                # Reference baselines (static graph, vector) (2 files)
├── DATA/                         # Empirical benchmark repositories
│   ├── PROSQA/                   # Meta Coconut DAG proof search dataset (train, val, test)
│   ├── CLUTRR/                   # Relational kinship composition graphs (k=2..10 hops)
│   └── generated_ood_data/       # ProntoQA first-order logic deduction chains (79 files)
├── results/                      # Checkpoints, evaluation logs, and visualization plots
│   ├── eval_prosqa_plots/        # Accuracy-vs-hop, ablation, and Coconut comparative curves
│   ├── prosqa_cond_A/            # Internal-only baseline checkpoint & vocab.pt
│   ├── prosqa_cond_B/            # Always-on external workspace checkpoint & vocab.pt
│   └── prosqa_cond_E/            # Learned external workspace checkpoint & vocab.pt
└── CODEBASE_MAP.md               # Auto-generated symbol index & import graph
```

---

## 3. Core Subsystems & Implementation Details

### 3.1 Model Architecture (`src/models/`)

| Module | File | Primary Abstractions | Key Mechanism & Responsibility |
| :--- | :--- | :--- | :--- |
| **Unified Workspace** | [`latent_workspace.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/latent_workspace.py) | `LatentWorkspace`, `WorkspaceSnapshot` | Central reasoning engine. Unrolls $T$ steps, orchestrating Read $\to$ EdgeAdapt $\to$ Activity $\to$ MessagePass $\to$ Write. Supports state snapshots for branching causal interventions. |
| **Input Encoder** | [`encoder.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/encoder.py) | `Encoder` | Projects 5-element fact tuples `(type, entity, key, val, op)` to latent dimension $d$, then accumulates facts into $N$ slots via round-robin modulo indexing $i \pmod N$. |
| **Message Passing** | [`message_passing.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/message_passing.py) | `MessagePassingLayer` | Relational GNN layers executing edge-conditioned slot-to-slot communication modulated by activity gates $A$. |
| **External Memory** | [`external_workspace.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/external_workspace.py) | `ExternalWorkspaceState` | Structured persistent tensor container: `records` $[B, M, d_{\text{rec}}]$, `mask` $[B, M]$, `types` $[B, M]$, tracking writes and pass flags. |
| **Write Controller** | [`externaliser.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/externaliser.py) | `WriteController`, `LearnedWriteController` | **Condition B**: Top-$K$ slot routing based on slot activity/norms. **Condition E**: Learned Gumbel-Softmax routing + continuous write gate $\bar{g}$ regularized by $\lambda_{\text{write}}$. |
| **Read Controller** | [`reader.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/reader.py) | `ReadController` | Multi-head cross-attention querying external records using global pooled latent state $Q$; injects retrieved values back into slot tensor $V$ via learned read gate. |
| **Activity Gating** | [`activity.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/activity.py) | `ActivityGate` | Dynamic slot allocation gating which slots actively participate in message-passing and readout. |
| **Dynamic Halting** | [`resolution.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/resolution.py) | `HaltGate` | Adaptive Computation Time (ACT) mechanism allowing adaptive step depths per instance. |
| **Multi-Turn Wrapper** | [`sequential_model.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/sequential_model.py) | `SequentialReasoningModel` | Carries latent states $V_{\text{prior}}$ and external scratchpad $W_{\text{prior}}$ across multi-turn reasoning dialogues. |
| **Readout & Decoder** | [`readout.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/readout.py), [`decoder.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/decoder.py) | `InvariantReadout`, `Decoder` | Permutation-invariant attention pooling over $N$ slots, mapped through a 2-layer MLP to task logits. |

---

### 3.2 Benchmark Data Ingestion & Adapters (`src/data/`)

| Adapter | File | Datasets Covered | Processing & Normalization Features |
| :--- | :--- | :--- | :--- |
| **ProntoQA & ProsQA** | [`prontoqa_adapter.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/prontoqa_adapter.py) | Meta Coconut ProsQA, ProntoQA | Regex-based 2-choice QA parser (`"Is X a Option0 or Option1?"`), extracts DAG proof depths ($k=3, 4, 5, 6$) from proof steps, produces balanced binary ground truth (52% / 48%). |
| **CLUTRR Adapter** | [`clutrr_adapter.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/clutrr_adapter.py) | CLUTRR (`gen_train23_test2to10`) | Direct AST parser on `proof_state` subgoals. Resolves chain lengths $k=2\dots 10$ from `task_name` and maps target kinship labels into 22 canonical classes. |
| **Synthetic Generators** | [`arithmetic.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/arithmetic.py), [`relational_graph.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/relational_graph.py) | Affordability, Obligation, Hard | Multi-turn sequence generators testing memory retention under numeric updates and relational graph queries. |
| **Dataset Core** | [`dataset.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/dataset.py) | All benchmarks | Unified `Vocabulary` tracking entity, relation, type, and op IDs; `ReasoningDataset`; and `collate_reasoning_batch` with tensor padding. |

---

### 3.3 Training, Optimization & Configuration (`src/training/`, `src/utils/`)

* **Loss Computation** ([`src/training/losses.py`](file:///c:/Users/user/Desktop/LIMINAL/src/training/losses.py)):
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda_{\text{halt}} \mathcal{L}_{\text{halt}} + \lambda_{\text{write}} \bar{g}$$
  Computes cross-entropy task loss, ACT ponder cost, and L1 write sparsity regularization.
* **Trainer** ([`src/training/trainer.py`](file:///c:/Users/user/Desktop/LIMINAL/src/training/trainer.py)):
  Implements full training epoch execution, cosine learning rate schedules, gradient clipping, validation evaluation, and metric logging (`metrics.csv`, `metrics.json`).
* **Checkpointing & Vocab Persistence** ([`src/utils/checkpoint.py`](file:///c:/Users/user/Desktop/LIMINAL/src/utils/checkpoint.py)):
  Supports directory-level resolution (`best.pt`, `checkpoint.pt`), safe loading under PyTorch 2.6 (`weights_only=False`), modular state-dict matching (`strict=False`), and vocabulary serialization (`vocab.pt`).
* **Configuration Hierarchy** ([`src/utils/config.py`](file:///c:/Users/user/Desktop/LIMINAL/src/utils/config.py)):
  Strict, frozen dataclasses: `ModelConfig`, `ActivityConfig`, `ResolutionConfig`, `ExternalConfig`, `TrainingConfig`, and root `Config`.

---

### 3.4 Diagnostic & Evaluation Test Suite (`scripts/`)

| Script | Purpose | Key Metric / Output |
| :--- | :--- | :--- |
| [`train_benchmark.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/train_benchmark.py) | Unified benchmark trainer | Trains Conditions A, B, and E on ProsQA and CLUTRR with `vocab.pt` persistence. |
| [`run_eval_benchmarks.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/run_eval_benchmarks.py) | Stratified evaluator | Stratifies accuracy across discrete proof depths ($k=3\dots 6$ on ProsQA, $k=2\dots 10$ on CLUTRR). |
| [`plot_eval_curves.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/plot_eval_curves.py) | Diagnostic visualizer | Generates Accuracy-vs-Hop curves, 3-way ablation summaries, and Coconut benchmark overlays. |
| [`diagnose_workspace_intervention.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/diagnose_workspace_intervention.py) | **Test 1**: Workspace Causal Ablations | Measures prediction flips and logit shifts under Zeroed, Shuffled, Noise, and Blocked-Read workspaces. |
| [`diagnose_encoding_preservation.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/diagnose_encoding_preservation.py) | **Test 2**: Encoding Bottleneck | Measures assigned-slot cosine similarity, slot contrast, and top-1 fact retrieval across $N \in \{8, 16, 32, 64\}$. |
| [`diagnose_reasoning_horizon.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/diagnose_reasoning_horizon.py) | **Test 3**: Reasoning Horizon | Evaluates inference dynamics across unroll horizons $T \in \{2, 4, 6, 8, 12\}$. |

---

## 4. Architectural Bottlenecks Discovered via Diagnostics

The execution of the three targeted diagnostic scripts on ProsQA exposed three critical mechanisms:

1. **Input Encoding Wash-Out (Test 2)**:
   In [`src/models/encoder.py`](file:///c:/Users/user/Desktop/LIMINAL/src/models/encoder.py#L79-L91), input facts are assigned round-robin modulo ($i \pmod N$) and averaged into slots. When ~382 facts are averaged across 8 slots (~48 facts/slot), the slots converge to the dataset's global mean vector (pairwise slot similarity = **0.9985**, contrast = **-0.0002**). Individual relational edges are destroyed before message-passing begins.
2. **Readout Disconnection (Test 1)**:
   In Condition B, zeroing, shuffling, or corrupting the external memory with Gaussian noise produced **0 prediction flips** out of 500 test samples (mean logit shift $\approx 1.26 \times 10^{-5}$). The decoder is functionally blind to the external workspace contents.
3. **Early Gate Collapse in Condition E**:
   Under L1 penalty $\lambda_{\text{write}} \bar{g}$, the optimizer silenced the write gate to $\bar{g} = 0.00014$ within 1 epoch to minimize regularizer loss while classification loss was stuck at $\ln(2) \approx 0.6931$.

---

## 5. Strategic Progression & Roadmap

```
Stage 1: Diagnostic Baselines (Completed)
├── Condition A (Internal): 51.8%
├── Condition B (Always-on): 51.8% (Causal intervention flips = 0)
└── Condition E (Learned): 51.8% (Gate collapsed to 0.00014)

Stage 2: Disambiguated Evaluation (Next Steps)
├── Branch 1: CLUTRR Benchmark (5-15 edges/story, bypasses input pooling trap)
│   ├── Test 1: Relational composition across k=2..10
│   ├── Test 2: Utility of external memory (Cond B > Cond A)
│   ├── Test 3: Selective gating (Cond E ≥ Cond B)
│   └── Test 4: Systematic length generalization (train k≤3 → test k=4..10)
└── Branch 2: Controlled Capacity Progression on ProsQA
    ├── Experiment C: 32 slots, dim=64, T=4 (Address input wash-out)
    ├── Experiment D: 32 slots, dim=64, T=8 (Address DAG propagation horizon)
    └── Experiment E: 32 slots, dim=64, T=8, Learned with L1 Warmup Schedule
```
