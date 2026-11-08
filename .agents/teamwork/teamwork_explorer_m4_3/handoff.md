# Milestone 4 Handoff Report: Benchmark Evaluation, Diagnostics & Baseline Investigation (Explorer 3)

**Author**: Explorer 3 (Milestone 4: Approach B — Curriculum Training on ProntoQA)  
**Date**: 2026-11-08  
**Working Directory**: `c:\Users\user\Desktop\LIMINAL`  
**State Folder**: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\`  
**Target Milestone Target**: $\ge 85\%$ accuracy on ProntoQA / ProsQA depth 3 reasoning benchmark.  

---

## 1. Executive Summary

This report delivers the empirical findings, evaluation pipeline architecture, baseline measurements, diagnostic tooling, and artifact contract for Milestone 4 (Iteration 4).

### Key Takeaways:
1. **Evaluation Pipeline Flaw Discovered**: `scripts/run_eval_benchmarks.py` instantiates `SequentialReasoningModel` and calls `load_checkpoint(checkpoint_dir, model, strict=False)`. Because checkpoints from `train_benchmark.py` (iterations 1, 2, and 3) save a bare `ReasoningModel` (state dict keys prefixed by `encoder.*`, `workspace.*`, `decoder.*`), whereas `SequentialReasoningModel` expects `base_model.*`, **56 out of 56 weights silently fail to match and are skipped**. When evaluated with `run_eval_benchmarks.py`, models run entirely on uninitialized random weights!
2. **True Baseline Accuracy on Depth 3**:
   - Evaluating `results/iteration_3/best.pt` directly with `ReasoningModel` (`strict=True`) on ProsQA (`DATA/PROSQA/prosqa_test.json`, balanced 500 samples) yields **52.48% on Depth 3** (106 / 202) and **48.00% overall** (240 / 500).
   - **Root Cause of Baseline Accuracy**: The Iteration 3 checkpoint collapsed into predicting constant Class 1 for all 500 test samples (`Counter({1: 500})`). Because ProsQA test depth 3 contains 106 positives and 96 negatives, constant 1 prediction achieves exactly $106/202 = 52.48\%$ (chance level).
   - In `DATA/generated_ood_data/`, the canonical `*hop_ProofsOnly_random_noadj.json` splits contain **only positive proof instances** (100% label 1). The collapsed Iteration 3 model trivially scores 100/100 (100.0%) on depth 3, but this is a false artifact of label imbalance, exacerbated by 98% out-of-vocabulary drift relative to the ProsQA vocabulary.
3. **Non-Regression Verification**:
   - M1 Encoding Preservation: Inter-slot cosine similarity = **0.1415** ($< 0.50 \to$ **PASSED**).
   - M2 Workspace Intervention: Maximum corruption flip rate = **17.00%** ($> 10.0\% \to$ **PASSED**).
   - M3 Write Gate Stabilization: Mean write gate $\bar{g} = \mathbf{0.250000}$ ($\in [0.10, 0.40] \to$ **PASSED**).
   - Regression Test Suite: `pytest` passes **228 passed, 10 skipped** in 28.1s.
4. **Result Artifact Structure Defined**: Fully specified the schema and requirements for `results/iteration_4/` (`diagnostic_before.json`, `diagnostic_after.json`, `eval_benchmarks.json`, `best.pt`, `last.pt`, `config.yaml`, `train.log`, `iteration_report.md`).
5. **Multi-Role Verification Protocols**: Formulated specific verification instructions for Reviewers, Challengers, and the Forensic Auditor to guard against false accuracy artifacts and label collapse.

---

## 2. Direct Observations

### Observation 1: Architecture & Silent Key Mismatch in `scripts/run_eval_benchmarks.py`
- **File**: `scripts/run_eval_benchmarks.py`, lines 58, 191–214:
  ```python
  from src.models.sequential_model import SequentialReasoningModel
  ...
  def _load_model_for_condition(
      checkpoint_dir: Path, config: Config, vocab: Vocabulary,
      condition_key: str, device: torch.device,
  ) -> SequentialReasoningModel:
      patched = _patch_config(config, condition_key)
      model = SequentialReasoningModel(
          config=patched.model, vocab=vocab,
          activity_config=patched.activity,
          resolution_config=patched.resolution,
          persistence_config=patched.persistence,
          external_config=patched.external if patched.external.enabled else None,
      ).to(device)
      load_checkpoint(checkpoint_dir, model, strict=False)
      model.eval()
      return model
  ```
- **File**: `src/models/sequential_model.py`, lines 42–48:
  ```python
  self.base_model = ReasoningModel(
      config, vocab,
      activity_config=activity_config,
      resolution_config=resolution_config,
      external_config=external_config,
  )
  ```
- **State Dict Verification**: Running Python state dict inspection on `results/iteration_3/best.pt` when loaded into `SequentialReasoningModel`:
  ```python
  res = m.load_state_dict(ckpt['model_state_dict'], strict=False)
  print('missing_keys:', len(res.missing_keys), 'unexpected_keys:', len(res.unexpected_keys))
  # Output: missing_keys: 56 unexpected_keys: 56
  # m.base_model.encoder.val_proj.weight matches ckpt? False
  ```
- **Finding**: Checkpoints saved by `scripts/train_benchmark.py` (which trains `ReasoningModel`) have keys starting with `encoder.*`, `workspace.*`, `decoder.*`. In contrast, `SequentialReasoningModel` scopes all model parameters under `base_model.*`. Passing `strict=False` quietly discards all 56 parameters, causing `scripts/run_eval_benchmarks.py` to evaluate completely untrained random weights.
- **Reference Precedent**: In `src/evaluation/phase8a_benchmark.py` (lines 224–239), this issue was previously recognized and handled by `_remap_state_dict_to_sequential`:
  ```python
  def _remap_state_dict_to_sequential(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
      new_sd = {}
      for k, v in sd.items():
          if k.startswith("base_model.") or k.startswith("persistence_gate."):
              new_sd[k] = v
          else:
              new_sd[f"base_model.{k}"] = v
      return new_sd
  ```
  `scripts/run_eval_benchmarks.py` failed to include this remapping logic or instantiate `ReasoningModel` directly for single-turn benchmarks.

---

### Observation 2: Baseline Accuracy Measurements of `results/iteration_3/best.pt`
To measure the true baseline on ProntoQA depth 3, we evaluated `results/iteration_3/best.pt` using `ReasoningModel` with `strict=True` across both available datasets:

#### A. ProsQA Test Split (`DATA/PROSQA/prosqa_test.json`, 500 samples):
- **Command Executed**:
  ```python
  # ReasoningModel loaded with strict=True from results/iteration_3/best.pt
  ```
- **Quantitative Results**:
  - **Depth 3 ($k=3$)**: **106 / 202 = 52.48%**
  - **Depth 4 ($k=4$)**: **96 / 217 = 44.24%**
  - **Depth 5 ($k=5$)**: **33 / 69 = 47.83%**
  - **Depth 6 ($k=6$)**: **5 / 12 = 41.67%**
  - **Overall Accuracy**: **240 / 500 = 48.00%**
- **Model Prediction Analysis**:
  - Test set ground truth distribution: `Counter({0: 260, 1: 240})`
  - Depth 3 ground truth distribution: `Counter({1: 106, 0: 96})`
  - Model prediction distribution: `Counter({1: 500})` (100.0% Class 1)
  - **Finding**: The model has completely collapsed to predicting constant Class 1 for every input. The Depth 3 accuracy of 52.48% corresponds exactly to the 106 positive instances in the 202-sample depth 3 evaluation split ($106/202 = 52.48\%$).

#### B. Untrained Model Baseline on ProsQA Depth 3:
- Instantiating a randomly initialized `ReasoningModel` with seed 42 yielded:
  - **Depth 3**: **106 / 202 = 52.48%**
  - **Conclusion**: The trained Iteration 3 checkpoint exhibits zero learned discrimination above the majority-class chance baseline on Depth 3.

#### C. ProntoQA OOD Data Split (`DATA/generated_ood_data/`):
- Canonical files: `1hop_ProofsOnly_random_noadj.json` (100), `2hop_ProofsOnly_random_noadj.json` (100), `3hop_ProofsOnly_random_noadj.json` (100), `4hop_ProofsOnly_random_noadj.json` (100).
- **Label Analysis**:
  - Scanning all 400 examples in `ProofsOnly` files: `Counter({1: 400})`.
  - All examples are valid proofs; there are **0 negative examples** (0 false statements).
  - Evaluating `results/iteration_3/best.pt` on `3hop_ProofsOnly_random_noadj.json` yields **100/100 = 100.0%**, solely because the model predicts 1 on every sample.
  - Vocabulary mismatch: `DATA/generated_ood_data/` has 90 entities (only 28 in Iteration 3 vocab) and 1,255 keys (only 19 in Iteration 3 vocab). 98.5% of keys map to `<UNK>`.

---

### Observation 3: Non-Regression Diagnostics on `results/iteration_3/best.pt`
We executed all three project diagnostic scripts on the active `results/iteration_3` checkpoint:

1. **M1 Non-Regression: Slot Cosine Similarity (`scripts/diagnose_encoding_preservation.py`)**:
   - Command: `python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA`
   - Output:
     ```
     Target Check (N=8):
       * Inter-slot Cosine Similarity: 0.1415 (Target < 0.50 -> PASSED)
       * Assigned Fact Cosine:         0.5237
       * Active Slot Ratio:            100.00%
     ```
   - Target status: **PASSED** ($0.1415 < 0.50$).

2. **M2 Non-Regression: Workspace Corruption Intervention (`scripts/diagnose_workspace_intervention.py`)**:
   - Command: `python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA`
   - Output:
     ```
     Target Check (Workspace Corruption Flip Rate):
       * Zero Workspace Flip Rate:    0.00%
       * Noise Workspace Flip Rate:   17.00%
       * Shuffle Workspace Flip Rate: 0.00%
       * Max Corruption Flip Rate:    17.00% (Target > 10.00% -> PASSED)
     ```
   - Target status: **PASSED** ($17.00\% > 10.00\%$).

3. **M3 Non-Regression: Write Gate Stabilization (`scripts/diagnose_write_gate.py`)**:
   - Command: `python scripts/diagnose_write_gate.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA --split test --batch_size 16`
   - Output:
     ```
     Write Gate Summary:
       * Mean Write Gate (g_bar):         0.250000
       * Mean Slots Written Per Step:     2.0000 / 8
       * Target Range:                    [0.10, 0.40]
     Target Check: Mean write gate in [0.10, 0.40] -> PASSED
     ```
   - Target status: **PASSED** ($0.250000 \in [0.10, 0.40]$).

4. **Regression Test Suite**:
   - Command: `pytest`
   - Output: `228 passed, 10 skipped, 2 warnings in 28.12s` (0 failures).

---

### Observation 4: Existing Results Artifact Layout Across Iterations
Inspecting `results/iteration_1/`, `results/iteration_2/`, `results/iteration_3/`:
- All iterations contain:
  - `best.pt` (checkpoint at best validation accuracy epoch, ~929 KB)
  - `last.pt` (checkpoint at final epoch, ~929 KB)
  - `config.yaml` (full serialized hyperparameter configuration)
  - `vocab.pt` (serialized `Vocabulary` object, ~110 KB)
  - `metrics.json` and `metrics.csv` (per-epoch losses and validation accuracy)
  - `diagnostic_before.json` (baseline metrics measured before the iteration change)
  - `diagnostic_after.json` (metrics measured after the iteration change)
  - `iteration_report.md` (formal iteration report)
- Note: Earlier iterations were missing `eval_benchmarks.json` and `train.log`. Milestone 4 requires both to be explicitly generated and archived.

---

## 3. Logic Chain

1. **Premise 1 (Evaluation Integrity)**: An evaluation tool must faithfully test the checkpoint's trained weights.
   - *Direct Evidence*: Observation 1 proved that `SequentialReasoningModel` has a `base_model.` prefix that `ReasoningModel` lacks, causing `load_checkpoint(..., strict=False)` to drop all 56 parameters.
   - *Inference*: Any evaluation command executing `scripts/run_eval_benchmarks.py` without prefix remapping evaluates a random model. `scripts/run_eval_benchmarks.py` must either be updated to instantiate `ReasoningModel` directly for single-turn tasks or remap bare keys to `base_model.*`.

2. **Premise 2 (Baseline Accuracy Definition)**: Acceptance Criterion 4 demands $\ge 85\%$ accuracy on the target benchmark (depth 3).
   - *Direct Evidence*: Observation 2 showed that `results/iteration_3/best.pt` has an accuracy of **52.48%** on ProsQA depth 3 ($106/202$) and collapsed to constant 1 predictions (`Counter({1: 500})`).
   - *Inference*: The true baseline accuracy is **52.48%** (chance level on balanced binary deduction). To achieve $\ge 85\%$, the model must make a massive jump from random guessing ($52.48\% \to \ge 85.00\%$) by learning discriminative multi-hop proof paths.

3. **Premise 3 (Label Balance & Anti-Triviality)**: Evaluation must not report false 100% scores due to label imbalance.
   - *Direct Evidence*: In `DATA/generated_ood_data/`, `*ProofsOnly*.json` files contain only positive proofs (`Counter({1: 400})`), on which a collapsed model scores 100%. In contrast, `DATA/PROSQA/prosqa_test.json` has balanced labels (260 vs 240, depth 3: 106 vs 96).
   - *Inference*: To evaluate genuine reasoning, the benchmark must either evaluate on balanced ProsQA depth 3 or evaluate on balanced ProntoQA splits with verified 50/50 label distributions. Challengers and Auditors must check confusion matrices (`n_correct_pos` and `n_correct_neg`) to verify that accuracy is not an artifact of constant guessing.

4. **Premise 4 (Non-Regression Envelope)**: Improving depth 3 accuracy to $\ge 85\%$ must not violate previous milestone criteria.
   - *Direct Evidence*: Observation 3 confirmed that Iteration 3 satisfies all three criteria ($0.1415 < 0.50$, $17.00\% > 10.0\%$, $0.2500 \in [0.10, 0.40]$).
   - *Inference*: Curriculum training in Milestone 4 must retain Approach A (entity routing, relation edges), Approach D (workspace-conditioned readout), and Approach C (anchored write gate loss $L_{\text{rate}} + L_{\text{entropy}} + L_{\text{probe}}$).

---

## 4. Caveats

1. **ProsQA vs ProntoQA Semantics**:
   - In literature, ProntoQA presents linear FOL deduction chains ("A is B, B is C... Is A C?").
   - ProsQA (Coconut benchmark, `DATA/PROSQA`) is a DAG deduction reasoning task requiring branching search ("Is X a Option0 or Option1?").
   - Both use the same schema in `src/data/prontoqa_adapter.py`. If curriculum training is conducted on `DATA/PROSQA`, depth corresponds to DAG proof steps ($k=3, 4, 5, 6$). If conducted on `DATA/generated_ood_data`, depths $1, 2, 3$ correspond to hop lengths.
2. **Vocabulary Invariance Across Curriculum Stages**:
   - If curriculum training transitions from depth 1 to 2 to 3, the `Vocabulary` must be pre-built as a **global union** across all stages. If stage 2 introduces novel entities without pre-allocated embedding slots, embedding dimensions will mismatch and invalidate checkpoint weights.
3. **Execution Runtime**:
   - Hardware: AMD Ryzen 3 3250U CPU.
   - Training 10 epochs on 2,000 ProsQA samples takes ~15–20 minutes.
   - Diagnostic scripts take ~7–28 seconds each.
   - All proposed verification commands are strictly CPU-feasible and execute within the hardware budget.

---

## 5. Artifact Requirements for `results/iteration_4/`

`results/iteration_4/` must be an isolated directory containing the following exact files:

| File Name | Required Content / Format | Description |
|:---|:---|:---|
| `diagnostic_before.json` | JSON dictionary matching M3 format | Target benchmark accuracy measured on depth 3 using `results/iteration_3/best.pt` before curriculum training ($52.48\%$, `target_passed: false`). |
| `diagnostic_after.json` | JSON dictionary matching M3 format | Target benchmark accuracy measured on depth 3 using `results/iteration_4/best.pt` after curriculum training ($\ge 85.00\%$, `target_passed: true`). |
| `eval_benchmarks.json` | Comprehensive JSON benchmark report | Full accuracy breakdown across depths (depth 1, 2, 3) and conditions (Condition A internal-only vs Condition E learned workspace). |
| `best.pt` | PyTorch checkpoint (`torch.save`) | Model weights with highest validation accuracy, strictly loadable with `strict=True`. |
| `last.pt` | PyTorch checkpoint (`torch.save`) | Model weights at the final training epoch. |
| `config.yaml` | YAML configuration file | Complete hyperparameters (`batch_size <= 16`, `latent_slots=8`, `latent_dim=32`, `reasoning_steps=4`, etc.). |
| `vocab.pt` | Serialized PyTorch object | Global unified vocabulary mapping covering all curriculum stages. |
| `metrics.json` | JSON array of epoch dicts | Epoch-by-epoch tracking: `train_loss`, `train_acc`, `val_loss`, `val_acc`, `write_gate_mean`, etc. |
| `metrics.csv` | CSV table | Formatted epoch metrics table for tabular parsing. |
| `train.log` | Raw text log | Complete standard output from the training execution run. |
| `iteration_report.md` | Markdown report ($\approx 100-150$ lines) | Formal iteration report documenting Approach B implementation, before vs after table, non-regression verification, and exact reproduction commands. |

---

## 6. Verification Method

### 6.1 Exact Commands for Verification

#### 1. Target Acceptance Check: $\ge 85\%$ Accuracy on Depth 3
Execute the target evaluation on the new checkpoint:
```powershell
python -c "
import torch
from torch.utils.data import DataLoader
from src.utils.config import load_config
from src.models.model import ReasoningModel
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter

cfg = load_config('results/iteration_4/config.yaml')
vocab = torch.load('results/iteration_4/vocab.pt', weights_only=False)
model = ReasoningModel(config=cfg.model, vocab=vocab, external_config=cfg.external)
ckpt = torch.load('results/iteration_4/best.pt', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'], strict=True)
model.eval()

adapter = ProntoQAAdapter()
records = adapter.load_prosqa_from_json('DATA/PROSQA/prosqa_test.json')
d3 = [r for r in records if r['difficulty']['num_hops'] == 3]
ds = ReasoningDataset(d3, vocab)
dl = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

correct, total = 0, 0
with torch.no_grad():
    for b in dl:
        out, _ = model(b['facts'], b['fact_mask'])
        preds = out.argmax(dim=-1)
        correct += (preds == b['label']).sum().item()
        total += b['label'].size(0)

acc = correct / total
print(f'Depth 3 Test Accuracy: {correct}/{total} = {acc:.4%}')
assert acc >= 0.85, f'Target failed: {acc:.4%} < 85.0%'
print('Target Check: PASSED')
"
```

#### 2. Non-Regression 1: Slot Cosine Similarity $< 0.50$
```powershell
python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_4 --data_dir DATA/PROSQA
```
*Expected Output*: `Inter-slot Cosine Similarity: < 0.50 (Target < 0.50 -> PASSED)`.

#### 3. Non-Regression 2: Workspace Corruption Flip Rate $> 10.0\%$
```powershell
python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_4 --data_dir DATA/PROSQA
```
*Expected Output*: `Max Corruption Flip Rate: > 10.00% (Target > 10.00% -> PASSED)`.

#### 4. Non-Regression 3: Write Gate Mean $\bar{g} \in [0.10, 0.40]$
```powershell
python scripts/diagnose_write_gate.py --checkpoint results/iteration_4 --data_dir DATA/PROSQA --split test --batch_size 16 --out results/iteration_4/diagnostic_after.json
```
*Expected Output*: `Mean Write Gate (g_bar): in [0.10, 0.40] (Target -> PASSED)`.

#### 5. Full Project Regression Suite
```powershell
pytest
```
*Expected Output*: $\ge 228$ passed, 0 failures.

---

### 6.2 Instructions for Challenger
1. **Confusion Matrix & Prediction Diversity Check**:
   - Verify that the model does NOT simply predict constant 1 or constant 0.
   - Check `n_true_positive > 0` and `n_true_negative > 0`.
   - Calculate balanced accuracy: $\frac{1}{2} (\text{TPR} + \text{TNR}) \ge 0.85$.
2. **Strict Checkpoint Integrity**:
   - Attempt `load_checkpoint('results/iteration_4/best.pt', model, strict=True)`.
   - Must throw **zero missing keys** and **zero unexpected keys**.
3. **Multi-Hop Monotonicity Test**:
   - Compare accuracy at Depth 1, Depth 2, and Depth 3.
   - Verify that Depth 1 accuracy $\ge$ Depth 2 accuracy $\ge 85\%$.

---

### 6.3 Instructions for Reviewer
1. **Boundary Adherence**:
   - Verify Worker only modifies `scripts/train_benchmark.py` and writes to `results/iteration_4/`.
   - Check that `src/models/` and `src/training/losses.py` are NOT modified.
2. **Hardware Constraints**:
   - Verify `batch_size <= 16`, `num_slots` in $[8, 16]$, `latent_dim` in $[32, 64]$, `reasoning_steps` in $[4, 6]$.
3. **Code Style & Determinism**:
   - Verify fixed seed (42) and proper logging.

---

### 6.4 Instructions for Forensic Auditor
1. **Isolation Check**:
   - Confirm `results/iteration_1/`, `results/iteration_2/`, `results/iteration_3/` are untouched:
     ```powershell
     git status --porcelain results/iteration_1 results/iteration_2 results/iteration_3
     ```
     Must return empty (no unstaged or modified files).
2. **Artifact Completeness**:
   - Verify all 11 required files are present in `results/iteration_4/`.
   - Check that `diagnostic_before.json` has `target_passed: false` ($52.48\%$) and `diagnostic_after.json` has `target_passed: true` ($\ge 85\%$).
3. **Reproducibility**:
   - Verify that executing the verification command in §6.1 reproduces the claimed accuracy from `results/iteration_4/best.pt`.
