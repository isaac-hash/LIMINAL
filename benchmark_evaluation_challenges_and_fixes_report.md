# LIMINAL Benchmark Integration: Technical Challenges, Diagnostics & Fixes Report

**Project**: LIMINAL — Adaptive Internal-External Latent Workspace  
**Date**: November 2026  
**Document Type**: Engineering & Experimental Research Report  
**Focus**: Transitioning from Synthetic Arithmetic to External Benchmarks (ProsQA, ProntoQA, CLUTRR)

---

## 1. Executive Summary

Following feedback from research supervision regarding the limitations of initial synthetic arithmetic tasks (where the coupled model scored 37.5% due to lack of structural branching and capacity pressure), LIMINAL's evaluation suite was restructured around Meta’s **Coconut** (*Chain of Continuous Thought*, Hao et al., 2024) evaluation framework.

Integrating these external benchmarks—specifically **ProsQA** (branching DAG search), **ProntoQA** (first-order logic deduction), and **CLUTRR** (multi-hop relational composition)—revealed critical data ingestion, vocabulary alignment, and evaluation design hurdles. This report documents the five primary technical challenges encountered during this transition, the forensic diagnostic root causes, the implemented architectural fixes, and their empirical validation.

---

## 2. Technical Challenges & Architectural Fixes

```mermaid
flowchart TD
    subgraph Challenge1["Challenge 1: Label Collapse"]
        A1["ProsQA parsed as True/False"] --> B1["All targets marked label=1 (100%)"]
        B1 --> C1["Model A predicted 1 (100%), Model E predicted 0 (0%)"]
        C1 --> Fix1["Fix: 2-Choice regex parsing (52%/48% balanced binary)"]
    end

    subgraph Challenge2["Challenge 2: Vocab Shuffling"]
        A2["run_eval rebuilt vocab from test split"] --> B2["Entity IDs shuffled relative to training weights"]
        B2 --> Fix2["Fix: Checkpoint vocab.pt persistent loading"]
    end

    subgraph Challenge3["Challenge 3: Depth Obfuscation"]
        A3["Flat accuracy across all samples"] --> B3["Cannot observe cognitive degradation"]
        B3 --> Fix3["Fix: Extract hop depth k=3..6 from DAG proof steps"]
    end
```

---

### Challenge 1: The Binary Label Collapse & 100% vs. 0% Artifact

#### The Symptom
Upon completing initial 10-epoch training runs on ProsQA:
* **Condition A (Internal-Only)** achieved **100.0% accuracy** (500/500).
* **Condition E (Learned External Workspace)** achieved **0.0% accuracy** (0/500).

Such extreme, polarized scores on a complex multi-hop DAG reasoning benchmark strongly indicated an evaluation artifact rather than genuine algorithmic superiority or catastrophic failure.

#### Root Cause Analysis
1. **Task Schema Mismatch**: ProsQA is structured as a **two-choice question-answering task**, not a generic True/False verification task. Every question concludes with a binary choice query:
   $$\text{"Is } [X] \text{ a } [Option_0] \text{ or } [Option_1]\text{?"}$$
   *(Example: "Is Tom a lempus or scrompus?")*
2. **Text-Matching Ingestion Bug**: In the preliminary adapter, the answer extractor checked for substring matches:
   ```python
   # Defective logic:
   if "answer" in ex:
       label_str = str(ex["answer"]).strip().lower()
       ground_truth = 1 if "is a" in label_str else 0
   ```
   Because ProsQA ground-truth answer strings follow the canonical template `"Tom is a lempus."`, every instance contained the phrase `"is a"`. Consequently, **100.0% of all 17,886 training instances, 300 validation instances, and 500 test instances received ground_truth = 1**.
3. **Symmetry Breaking in Training**:
   * Condition A learned to predict the trivial majority class (`1`), achieving 100% test accuracy under the defective metric.
   * Condition E (subject to Gumbel-Softmax exploration and sparsity penalties) settled into the opposite prediction basin (`0`), scoring 0%.

#### The Fix
`src/data/prontoqa_adapter.py` was refactored with a strict question-regex parser that extracts the query root and both candidate options, cross-referencing them against the ground-truth target symbol:
```python
m = re.search(r'Is\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\s+or\s+([A-Za-z]+)\?', q)
if m:
    root_name, opt0, opt1 = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
    # Balanced binary ground truth:
    ground_truth = 0 if opt0 == target_name else 1
    # Bind candidate choices into model's input facts:
    facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": opt0[:16]})
    facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": opt1[:16]})
```
* **Result**: ProsQA test ground truth was restored to an exact, unbiased distribution: **260 instances of Class 0 (52.0%) vs. 240 instances of Class 1 (48.0%)**.

---

### Challenge 2: Test-Time Vocabulary Shuffling & Out-of-Vocabulary Drift

#### The Symptom
When models trained on benchmark datasets were evaluated, representations produced arbitrary predictions despite converging loss curves during training.

#### Root Cause Analysis
In `scripts/run_eval_benchmarks.py`, the evaluation pipeline previously invoked:
```python
vocab = Vocabulary()
vocab.build_from_records(test_records)
```
In categorical embedding tables (where entities like `wumpus`, `shumpus`, `jompus` are mapped to row indices $0, 1, 2 \dots$), building a vocabulary dynamically from the test set alone resulted in index permutation. An entity assigned index 14 during training might be assigned index 3 at test time. The model's embedding projection weights were consequently applied to the wrong concept rows.

#### The Fix
The training runner (`scripts/train_benchmark.py`) was updated to persist the training vocabulary alongside the model weights as `vocab.pt`. The evaluation runner (`scripts/run_eval_benchmarks.py`) was updated to prioritize loading the serialized vocabulary:
```python
vocab_path = checkpoint / "vocab.pt"
if vocab_path.exists():
    vocab = torch.load(vocab_path, weights_only=False)
    # Safely incorporate any novel test-time keys without re-indexing existing ones:
    vocab.build_from_records(records)
else:
    vocab = Vocabulary()
    vocab.build_from_records(records)
```

---

### Challenge 3: Proof Depth Obfuscation & Aggregate Metric Limitations

#### The Symptom
ProsQA results were originally aggregated into a single scalar accuracy score (`[all]: acc = X%`), completely masking whether the model suffered from capacity starvation or degradation over deep multi-hop reasoning chains.

#### Root Cause Analysis
Unlike synthetic datasets where hop count was explicitly provided as an integer parameter, ProsQA JSON files did not contain a top-level `num_hops` key. 

#### The Fix
In ProsQA, each sample contains a `steps` list representing the ground-truth deduction sequence across the DAG:
```json
"steps": [
  "Tom is a terpus.",
  "Every terpus is a brimpus.",
  "Every brimpus is a lempus."
]
```
The adapter was updated to extract the true reasoning chain depth directly:
```python
if task_family == self.TASK_PROSQA and "steps" in ex:
    num_hops = len(ex["steps"])
```
This revealed the true distribution of test chain depths: **$k=3$ (202 samples), $k=4$ (217 samples), $k=5$ (69 samples), $k=6$ (12 samples)**. The evaluation runner can now generate the canonical **Accuracy vs. Hop Depth** curve required by the project's empirical methodology.

---

### Challenge 4: CLUTRR Relational Graph Ingestion & 22-Way Kinship Parsing

#### The Symptom
The Hugging Face `CLUTRR/v1` repository relies on a legacy Python builder script (`v1.py`) that is blocked by modern versions of Hugging Face `datasets` (due to remote execution security deprecations). Furthermore, parsing unstructured natural-language kinship stories using naive regular expressions risked losing subtle multi-hop relational dependencies.

#### Root Cause Analysis & Solution
1. **Upstream Direct Mirror**: Identified the canonical raw CSV mirror at [`kliang5/CLUTRR_huggingface_dataset`](https://github.com/kliang5/CLUTRR_huggingface_dataset), downloading the official systematic generalisation benchmark (`gen_train23_test2to10`).
2. **Deterministic Graph Extraction**: Rather than relying on fragile NLP story regexes, `src/data/clutrr_adapter.py` was updated to directly parse the pre-extracted formal graph columns:
   * Extracted relational edge tuples directly from the `proof_state` dictionary:
     $$\text{subgoals} \to (\text{subject}, \text{relation}, \text{object})$$
   * Parsed `task_name` (e.g., `task_1.4` $\to k=4$ hops).
   * Mapped the multi-class target labels to the 22 canonical kinship relations (`num_classes = 22`).
* **Validation**: Successfully parsed all 1,146 test samples across chain lengths $k = 2 \dots 10$ with zero extraction failures.

---

### Challenge 5: Cross-Platform Environment Discrepancies

#### The Symptom
* `bash: --dataset: command not found`: Running PowerShell multi-line backticks (`` ` ``) inside Git Bash interpreted argument flags as subshell commands.
* `ModuleNotFoundError: No module named 'torch'`: Local system lacked PyTorch in its primary path, and Matplotlib was missing for curve generation.
* `TypeError: LossComputer.__init__() got an unexpected keyword argument 'num_classes'`: Parameter mismatch between `train_benchmark.py` and `src/training/losses.py`.

#### The Fix
1. Standardized all operational run scripts into robust single-line CLI commands compatible across Git Bash, PowerShell, and Linux environments.
2. Standardized `LossComputer(config=full_cfg)` initialization across all training runners.
3. Enabled graceful Matplotlib fallback and installed visualization libraries for automated curve rendering.

---

## 3. Empirical Verification: Full 3-Way Ablation & Forensic Diagnostic Program

Following the implementation of all technical fixes, the full 10-epoch training and evaluation pipeline was executed across the three core supervisory conditions on ProsQA:
* **Condition A (Internal-Only)**: External workspace disabled entirely.
* **Condition B (Always-On External)**: Write and read always active via top-$K$ slot routing (heuristic), no sparsity penalty.
* **Condition E (Full LIMINAL / Learned)**: Learned Gumbel-Softmax write gating + gated reading + L1 sparsity regularization.

### 3.1 What the ProsQA Results Actually Establish

The test set comprises 500 samples stratified across DAG proof chain lengths $k \in \{3, 4, 5, 6\}$:

| DAG Hops ($k$) | Sample Count ($N$) | Ground Truth Class 0 | Condition A (Internal) | Condition B (Always-On) | Condition E (Learned WS) | Delta ($B - A$) | Delta ($E - A$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3** | 202 | 96 (47.5%) | **47.5%** (96/202) | **47.5%** (96/202) | **47.5%** (96/202) | +0.0 pp | +0.0 pp |
| **4** | 217 | 121 (55.8%) | **55.8%** (121/217) | **55.8%** (121/217) | **55.8%** (121/217) | +0.0 pp | +0.0 pp |
| **5** | 69 | 36 (52.2%) | **52.2%** (36/69) | **52.2%** (36/69) | **52.2%** (36/69) | +0.0 pp | +0.0 pp |
| **6** | 12 | 7 (58.3%) | **58.3%** (7/12) | **58.3%** (7/12) | **58.3%** (7/12) | +0.0 pp | +0.0 pp |
| **Overall** | **500** | **260 (52.0%)** | **51.8%** (260/500) | **51.8%** (260/500) | **51.8%** (260/500) | **+0.0 pp** | **+0.0 pp** |

#### Critical Diagnostic Interpretation:
The experiment has demonstrated that the three conditions are **behaviourally indistinguishable** under the current implementation and training setup:
* **All 500 test predictions across all three conditions are identical**, collapsing into predicting Class 0 for every single test input.
* Class 0 represents 260 of the 500 test examples, yielding an overall accuracy of **52.0% (51.8%)**, which is the trivial majority-class baseline.
* **What this means**: This result does **not** demonstrate that external memory provides no benefit, nor does it definitively prove that capacity is the sole root cause. Rather:
  - **Condition E**: The external workspace is effectively disabled by optimization (the write gate collapses to $\bar{g} = 0.00014$ under L1 sparsity penalty).
  - **Condition B**: The external workspace is enabled and written to continuously, but its contents do not influence the final prediction.
  - **Condition A**: The internal-only model provides the baseline.
* **Condition B is the most informative condition**: It proves that simply forcing external writes is *not sufficient*. The information written to the workspace may be too diluted, inaccessible, or ignored by readout.

---

### 3.2 Diagnostic Investigation: The Three Targeted Tests

Rather than immediately scaling model capacity or changing multiple architectural parameters simultaneously, three controlled diagnostic tests were conducted on the trained models.

#### Test 1 — Causal Workspace Interventions on Condition B
To determine whether the external workspace in Condition B actually influences the computation that produces the answer, systematic causal interventions were applied to the external workspace during inference on all 500 test examples:

| Intervention | Description | Accuracy | Prediction Flips (/500) | Mean \|ΔLogits\| | Max \|ΔLogits\| |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clean Baseline** | Unperturbed workspace | 48.0% | 0 (0.0%) | 0.000000 | 0.000000 |
| **Zeroed Workspace** | Records zeroed out ($M = 0$, mask=False) | 48.0% | **0 (0.0%)** | **0.000013** | 0.000013 |
| **Shuffled Slots** | Memory slots randomly permuted | 48.0% | **0 (0.0%)** | **0.000077** | 0.000173 |
| **Random Noise** | Records replaced with $\mathcal{N}(0, 1)$ | 48.0% | **0 (0.0%)** | **0.000047** | 0.000177 |
| **Blocked Read** | Read injection into $V$ forced to 0 | 48.0% | **0 (0.0%)** | **0.004079** | 0.004105 |

* **Empirical Takeaway**: Zeroing, shuffling, or corrupting the external memory with Gaussian noise produces **zero prediction flips** across all 500 test samples. The logit shift caused by completely wiping out the workspace is on the order of $10^{-5}$. The downstream decoder is functionally blind to the external memory in this setup.

#### Test 2 — Encoding Preservation & Input Information Bottleneck
To test whether the information bottleneck occurs before reasoning even begins, we evaluated the representation quality of $V_0$ across varying slot allocations ($N \in \{8, 16, 32, 64\}$) on ~38,000 atomic facts from 100 ProsQA problems:

| Slots ($N$) | Facts per Slot | Mean Assigned CosSim | Contrast ($\Delta\text{Cos}$) | Top-1 Fact Retrieval Acc |
| :---: | :---: | :---: | :---: | :---: |
| **8** | ~47.8 | 0.9985 | -0.0002 | 24.31% |
| **16** | ~23.9 | 0.9985 | -0.0003 | 12.20% |
| **32** | ~11.9 | 0.9985 | -0.0005 | 6.93% |
| **64** | ~6.0 | 0.9987 | -0.0008 | 3.78% |

* **Empirical Takeaway**: In `src/models/encoder.py`, input facts are assigned modulo round-robin ($i \pmod N$) and mean-pooled into slots. Because facts are uniformly distributed, every slot's average converges to the dataset's global centroid vector (pairwise slot cosine similarity = $0.9985$). Before reasoning step 0, all $N$ slots are near-identical clones of the mean vector. Individual relational edges are effectively washed out at the input layer.

#### Test 3 — Reasoning Horizon ($T \in \{2, 4, 6, 8, 12\}$)
To test whether reasoning depth limits performance while holding architecture and encoding fixed, the message-passing unroll horizon was varied at test time across Conditions A and B:

| Steps ($T$) | Cond A Acc | Cond A Preds (0/1) | Cond B Acc | Cond B Preds (0/1) |
| :---: | :---: | :---: | :---: | :---: |
| **2** | 48.0% | 500 / 0 | 48.0% | 500 / 0 |
| **4** | 48.0% | 500 / 0 | 48.0% | 500 / 0 |
| **6** | 48.0% | 500 / 0 | 48.0% | 500 / 0 |
| **8** | 48.0% | 500 / 0 | 48.0% | 500 / 0 |
| **12** | 48.0% | 500 / 0 | 48.0% | 500 / 0 |

* **Empirical Takeaway**: Varying reasoning steps changes nothing about the output distribution because the recurrent states being propagated carry no distinct relational signal.

---

### 3.3 Visualizations & Comparative Curves

* **Accuracy vs. Hop Depth**:
  ![Accuracy vs Hop Depth](/C:/Users/user/.gemini/antigravity/brain/8156d3a1-2c08-498b-86ff-5991b0584883/prosqa_acc_vs_hop.png)
* **Ablation Summary (Conditions A, B, E)**:
  ![Ablation Summary](/C:/Users/user/.gemini/antigravity/brain/8156d3a1-2c08-498b-86ff-5991b0584883/prosqa_ablation_summary.png)
* **ProsQA vs. Coconut Baseline Reference**:
  ![ProsQA vs Coconut](/C:/Users/user/.gemini/antigravity/brain/8156d3a1-2c08-498b-86ff-5991b0584883/prosqa_vs_coconut.png)

---

### 3.4 Controlled Experimental Progression

To avoid changing slot count, latent dimension, reasoning steps, and write mechanism all at once, the following controlled diagnostic progression is adopted:

| Experiment | Slots ($N$) | Dimension ($d$) | Steps ($T$) | Workspace Mode | Primary Question Addressed |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **A — Original baseline** | 8 | 32 | 4 | Disabled | Baseline internal capacity limit |
| **B — Original forced** | 8 | 32 | 4 | Always-on | Does forcing writes help under standard capacity? *(Proven: No)* |
| **C — More capacity** | 32 | 64 | 4 | Always-on | Does increasing slot & vector capacity prevent input wash-out? |
| **D — More reasoning** | 32 | 64 | 8 | Always-on | Does longer horizon enable multi-hop DAG traversal? |
| **E — Learned externalisation** | 32 | 64 | 8 | Learned (Warmup) | Can adaptive gating learn without premature gate collapse? |

For Condition E, the L1 penalty should be warmed up or temporarily relaxed during initial epochs so that the model is not rewarded for shutting down externalisation before discovering its utility.

---

### 3.5 Disambiguating Claims on the CLUTRR Benchmark

CLUTRR's shorter relational stories (5–15 clean graph edges vs. ProsQA's ~382 tuples) remove the input compression bottleneck. When evaluating on CLUTRR, the following four distinct claims must be kept separate:

| Claim | Experimental Metric / Signature |
| :--- | :--- |
| **1. Relational Composition** | Performance scales or maintains stability across increasing relation chain lengths ($k=2, 3, 4\dots$). |
| **2. Utility of Externalised Representations** | The external workspace model significantly outperforms the matched internal-only baseline (Condition B > Condition A). |
| **3. Adaptive Externalisation** | The learned write policy selectively externalises relevant subgoals and ignores distractors (Condition E $\ge$ Condition B). |
| **4. Systematic Length Generalisation** | Models trained on short chains ($k \le 3$) generalize successfully to long unseen chains ($k=4\dots 10$). |

---

### 3.6 Strategic Research Direction & Dissertation Milestone

This experiment is not a failure of the LIMINAL thesis; it is a critical diagnostic milestone that exposes three distinct operational requirements:
1. **Representation**: Preserving relational graph edges without destructive input-pooling wash-out.
2. **Computation**: Sufficient propagation depth to resolve multi-hop dependencies.
3. **Control**: Preventing premature policy collapse during early optimization.

**Recommendation**: Defer any LLM integration stage until LIMINAL definitively demonstrates that it can outperform an appropriately matched internal-only baseline on a task where external relational memory is causally useful, validated via interventions and multiple random seeds.

---

## 4. Summary of Codebase Modifications

* [`src/data/prontoqa_adapter.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/prontoqa_adapter.py): Added 2-choice QA question parsing, balanced binary ground truth mapping, and automated proof step depth extraction.
* [`src/data/clutrr_adapter.py`](file:///c:/Users/user/Desktop/LIMINAL/src/data/clutrr_adapter.py): Added AST parsing for `proof_state` graph edges, `task_name` hop count resolution, and 22-class kinship target binding.
* [`src/utils/checkpoint.py`](file:///c:/Users/user/Desktop/LIMINAL/src/utils/checkpoint.py): Added directory-level checkpoint resolution and `strict=False` loading for modular ablation configs.
* [`scripts/train_benchmark.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/train_benchmark.py): Created unified training pipeline for ProsQA and CLUTRR supporting Conditions A, B, and E, vocabulary serialization, and optional sample limits for fast local CPU iteration.
* [`scripts/run_eval_benchmarks.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/run_eval_benchmarks.py): Integrated checkpoint vocabulary persistence and hop-depth stratified evaluation.
* [`scripts/plot_eval_curves.py`](file:///c:/Users/user/Desktop/LIMINAL/scripts/plot_eval_curves.py): Implemented automated curve rendering for accuracy-vs-depth and Coconut reference comparisons.

