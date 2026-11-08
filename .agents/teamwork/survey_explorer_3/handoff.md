# Comprehensive Survey Report: Diagnostics, Evaluation Benchmarks, Baselines, and Infrastructure (Phase 0)

## 1. Observation

### 1.1 Hardware & Runtime Environment
- **Command**: `python -c "import sys, torch; print('Python:', sys.version); print('Torch:', torch.__version__, 'CUDA available:', torch.cuda.is_available()); print('Device:', torch.device('cuda' if torch.cuda.is_available() else 'cpu'))"`
- **Result**:
  ```text
  Python: 3.15.2 (tags/v3.15.2:5e58eaa, Oct 25 2026, 17:27:03) [MSC v.1951 64 bit (AMD64)]
  Torch: 2.15.0+cpu CUDA available: False
  Device: cpu
  ```
- **CPU Platform**: AMD Ryzen 3 3250U with Radeon Graphics (2 cores, 4 threads), 12GB RAM, Windows OS, PowerShell terminal.
- **Test Suite Status**: Executed `pytest`. Output:
  ```text
  ================ 164 passed, 10 skipped, 2 warnings in 15.55s =================
  ```
  The test suite completes cleanly in ~15.5 seconds on CPU.

---

### 1.2 `scripts/diagnose_encoding_preservation.py` Investigation
- **File Location**: `scripts/diagnose_encoding_preservation.py` (177 lines).
- **Slot Cosine Similarity Computation**:
  - Fact representation: Lines 79-93 pass tokens `[type, entity, key, val, op]` through respective embedding layers and `fact_mlp` (dim 5 * embed_dim -> latent_dim), followed by $L_2$ normalization:
    `fact_vecs_norm = F.normalize(fact_vecs, p=2, dim=-1)` (line 93).
  - Slot representation: Lines 96-97 run the Encoder forward pass:
    `V_0 = encoder(facts, fact_mask)`
    `V_0_norm = F.normalize(V_0, p=2, dim=-1)`
  - Similarity Tensor: Line 100 computes the pairwise cosine similarity between each fact and all $N$ slots:
    `sim = torch.einsum("bmd,bnd->bmn", fact_vecs_norm, V_0_norm)`
  - Assigned Slot Cosine & Contrast:
    - Line 102 defines assigned slot: `slot_idx = (torch.arange(max_facts, device=device) % N)`.
    - Line 111 extracts cosine similarity to assigned slot: `s_cos = sim[b, i, s_assigned].item()`.
    - Line 118 calculates distinctiveness (contrast): `contrast = s_cos - max_other`, where `max_other = max_{s' != s(i)} sim[b, i, s']`.
    - Line 122 computes Top-1 Retrieval: `all_cos.argmax().item() == s_assigned`.
- **Inputs Used**:
  - Dataset: `DATA/PROSQA/prosqa_test.json` loaded via `ProntoQAAdapter.load_prosqa_from_json()` (lines 148-149, evaluates first 100 samples, ~38,000 atomic facts).
  - Vocabulary: `results/prosqa_cond_B/vocab.pt` (line 147).
  - Weights: `results/prosqa_cond_B/best.pt` (lines 55-61).
  - Evaluates across slot counts $N \in [8, 16, 32, 64]$ with `latent_dim=32` on CPU.
- **Empirical Baseline Values**:
  - Execution command: `python scripts/diagnose_encoding_preservation.py`
  - Output verbatim:
    ```text
    ===========================================================================
      TEST 2: ENCODING PRESERVATION & INFORMATION BOTTLENECK DIAGNOSTICS
      Samples: 100 ProsQA problems (~38,000 atomic facts tested)
    ===========================================================================

    Slots (N)  | Facts/Slot   | Assigned CosSim  | Contrast (ΔCos)  | Top-1 Retrieval
    ---------------------------------------------------------------------------
    8          | 47.8         | 0.9985           | -0.0002          | 24.32         %
    16         | 23.9         | 0.9985           | -0.0003          | 12.20         %
    32         | 11.9         | 0.9985           | -0.0005          | 6.93          %
    64         | 6.0          | 0.9987           | -0.0008          | 3.78          %
    ===========================================================================
    ```
  - Off-diagonal pairwise slot-to-slot cosine similarity directly measured on `results/prosqa_cond_B`:
    $E_{i \ne j}[\cos(V_0[i], V_0[j])] = 0.999877$.
- **Evaluation of Target (< 0.5)**:
  - Both assigned slot cosine ($\sim 0.9985$) and pairwise inter-slot cosine ($\sim 0.9999$) are currently $\ge 0.5$ (in fact near 1.0).
  - Facts distributed via `i % N` modulo scatter result in slots converging to identical global centroid representations, giving negative contrast ($\Delta\text{Cos} \le -0.0002$).
  - Target `< 0.5` requires entity-factored slot routing (Iteration 1: Approach A) so each slot preserves unique entity subgraphs.

---

### 1.3 `scripts/diagnose_workspace_intervention.py` Investigation
- **File Location**: `scripts/diagnose_workspace_intervention.py` (211 lines).
- **Workspace Corruption Flip Rate Measurement**:
  - Lines 48-114 run evaluation over 500 test samples comparing a clean forward pass vs intervened pass.
  - Interventions implemented via forward pre-hook on `model.workspace.read_controller` (lines 65-99):
    1. `clean`: Unperturbed baseline pass.
    2. `zero`: Records zeroed (`ws_mod.records.zero_()`), mask set to False.
    3. `shuffle`: External slots randomly permuted along dim 1 (`torch.randperm(M)`).
    4. `noise`: External slots replaced with standard Gaussian noise $\mathcal{N}(0, I)$ (`torch.randn_like`), mask set to True.
    5. `block_read`: Forward hook restores unmodified $V_{in}$ to block external read injection.
  - Metrics tracked:
    - `prediction_flips`: Count of samples where `clean_pred != interv_pred` (line 120).
    - `flip_rate`: `flips / total` (line 130).
    - `mean_logit_shift`: `torch.abs(interv_logits - clean_logits).mean()` (line 122).
    - `max_logit_shift`: `torch.abs(interv_logits - clean_logits).max()` (line 123).
- **Empirical Baseline Values**:
  - Execution command: `python scripts/diagnose_workspace_intervention.py`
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
    zero         |  48.00%  |    0 ( 0.0%) |       0.000013 |       0.000013
    shuffle      |  48.00%  |    0 ( 0.0%) |       0.000097 |       0.000216
    noise        |  48.00%  |    0 ( 0.0%) |       0.000044 |       0.000177
    block_read   |  48.00%  |    0 ( 0.0%) |       0.004079 |       0.004105
    ========================================================================
    ```
- **Evaluation of Target (> 10%)**:
  - Baseline flip rate is **0.0%** across all 500 samples (0 flips under zero, shuffle, noise, or block_read).
  - Mean logit shifts are negligible ($1.3 \times 10^{-5}$ under zeroing), confirming the decoder is completely detached from the external workspace.
  - Target `flip_rate > 10%` (> 50 flips out of 500) will be achieved in Iteration 2 (Approach D) by conditioning the readout directly on external workspace records via cross-attention.

---

### 1.4 `scripts/run_eval_benchmarks.py` Investigation
- **File Location**: `scripts/run_eval_benchmarks.py` (521 lines).
- **How Evaluation Runs**:
  - Accepts CLI flags: `--dataset`, `--split`, `--data_dir`, `--conditions`, `--min_hops`, `--max_hops`, `--checkpoint`, `--out`, `--batch_size`, `--seed`.
  - Loops over ablation conditions:
    - Condition A: `internal_only` (external workspace disabled).
    - Condition B: `always_on` (write+read always active, heuristic top-K).
    - Condition C: `read_only` (write disabled, read active).
    - Condition D: `write_only` (write active, read disabled).
    - Condition E: `learned` (full LIMINAL with learned Gumbel write gate).
  - Groups dataset records by `num_hops` / `hop_depth` and evaluates exact-match accuracy per hop.
- **Metrics Reported**:
  - `accuracy`: Exact-match accuracy ($[0.0, 1.0]$).
  - `n_correct` & `n_examples`: Number of correct predictions and sample size per hop depth.
  - Generates accuracy-vs-hop curves: JSON output saved to `{out_dir}/{dataset}_{split}_ablation.json`.
- **Supported Benchmarks**:
  1. `prontoqa`:
     - Evaluated on proof depths (hops 1, 2, 3, 4, 5).
     - Loaded via `src/data/prontoqa_adapter.py:load_prontoqa`.
     - Supports local JSON files in `DATA/generated_ood_data/` (e.g. `*hop_ProofsOnly_random_noadj.json`) or HuggingFace (`tasksource/prontoqa`).
  2. `prosqa`:
     - DAG-structured multi-hop deduction (hops 3 to 6).
     - Loaded via `load_prosqa` from `DATA/PROSQA/` (`prosqa_test.json`, `prosqa_train.json`, `prosqa_valid.json`).
  3. `clutrr`:
     - Kinship reasoning over family trees with distractors (hops 2 to 10).
     - Loaded via `src/data/clutrr_adapter.py:load_clutrr` from `DATA/CLUTRR/gen_train23_test2to10/`.
     - 22 kinship target classes (`len(KINSHIP_RELATIONS)`).
- **Critical Architectural Inconsistency Discovered**:
  - Line 201: `model = SequentialReasoningModel(...)`.
  - Line 212: `load_checkpoint(checkpoint_dir, model, strict=False)`.
  - Observed keys in `SequentialReasoningModel`: prefixed with `base_model.` (e.g. `base_model.encoder.type_embed.weight`).
  - Observed keys in checkpoints saved by `train_benchmark.py`: not prefixed (e.g. `encoder.type_embed.weight`).
  - With `strict=False`, `model.load_state_dict()` silently matches **zero keys**!
  - When evaluating `ReasoningModel` checkpoints, `run_eval_benchmarks.py` evaluated models with completely random uninitialized weights, explaining the 0.0% accuracy recorded in `results/eval_prontoqa/prontoqa_test_ablation.json`.

---

### 1.5 Existing Results & `results/iteration_N/` Structure
- **Current `results/` Baselines**:
  - `results/prosqa_cond_A`: Validation accuracy 48.0% (chance baseline 52.0%). `condA_final_check.json` reveals representation collapse: between-example std = $7.56 \times 10^{-8}$, predicting class 1 for all 500 samples.
  - `results/prosqa_cond_B`: Validation accuracy 48.0%, clean test accuracy 48.0%, 0 flips under workspace corruption.
  - `results/prosqa_cond_E`: Validation accuracy 48.0%, write gate lambda penalty inactive or collapsed.
  - `results/progression/`: Contains experimental exploratory training runs (`fit_A2`, `fit_V6_query_plus_gate`, etc.). In `fit_V6_query_plus_gate`, train accuracy reached 74.6% but validation accuracy remained at ~53%, showing severe overfitting on complex DAGs without depth curriculum.

---

## 2. Logic Chain

1. **Information Bottleneck in Positional Encoder (Observation 1.2)**:
   - In `Encoder.slot_index()`, positional routing computes `i % N` over ~382 input facts.
   - Because facts are exchangeable bags, each slot accumulates ~48 facts randomly sampled across the problem.
   - By the Law of Large Numbers, the average vector in each slot converges to the sample centroid.
   - This directly produces:
     - Assigned slot cosine similarity = 0.9985
     - Inter-slot pairwise cosine similarity = 0.999877
     - Contrast $\Delta\text{Cos} = -0.0002$
   - Thus, slots are indistinguishable before message-passing even begins, leading to between-example variance collapsing to $10^{-8}$ and model accuracy plateauing at chance (48-52%).
   - Therefore, Iteration 1 (Approach A: Entity-keyed slot routing and relation edge injection) is fundamentally required to drop slot cosine similarity below 0.5.

2. **Decoder Detachment from External Workspace (Observation 1.3)**:
   - In Condition B (always-on external workspace), all causal interventions (zeroing, shuffling, Gaussian noise, blocking read) yield **0 flips / 500 samples** and logit shifts $< 4 \times 10^{-3}$.
   - The decoder reads solely from the pooled internal slot state $V_T$, and message passing from read vectors is completely ignored by the downstream prediction head.
   - Therefore, Iteration 2 (Approach D: Workspace-conditioned readout fusing pooled internal state with cross-attention over external memory records) is mandatory to create causal dependence and achieve `flip_rate > 10%`.

3. **Evaluation Script Weight Loading Bug (Observation 1.4)**:
   - `scripts/train_benchmark.py` instantiates and checkpoints `ReasoningModel`.
   - `scripts/run_eval_benchmarks.py` instantiates `SequentialReasoningModel` where all `ReasoningModel` parameters are nested under `base_model.*`.
   - Because `load_checkpoint` uses `strict=False`, none of the weights are loaded when evaluating `ReasoningModel` checkpoints with `run_eval_benchmarks.py`.
   - Independent verification or evaluation during the iterations must load weights into `model.base_model` or evaluate `ReasoningModel` directly for single-turn benchmarks (ProntoQA / ProsQA).

4. **Curriculum Training Necessity for >= 85% Accuracy (Observations 1.4 & 1.5)**:
   - Direct training on complex 4-6 hop ProsQA DAGs results in memorization / overfitting (train acc 74.6%, val acc 53.0% in `fit_V6_query_plus_gate`).
   - `DATA/generated_ood_data/` contains isolated canonical depth splits (`1hop_ProofsOnly_random_noadj.json`, `2hop_ProofsOnly_random_noadj.json`, `3hop_ProofsOnly_random_noadj.json`).
   - Starting training on depth 1, then graduating to depth 2, and finally depth 3 (Iteration 4: Approach B) provides the step-by-step inductive bias necessary to reach $\ge 85\%$ accuracy without representation collapse.

---

## 3. Caveats

1. **HuggingFace Network Access**: `run_eval_benchmarks.py` defaults to HuggingFace for ProntoQA if `--data_dir` is omitted. In sandboxed or offline environments, HuggingFace download will fail. Local files in `DATA/generated_ood_data/` and `DATA/PROSQA/` must always be explicitly specified via `--data_dir`.
2. **Batch Size Defaults in Existing Scripts**: `train_benchmark.py` has a default `--batch_size 32`, whereas the hardware constraint for AMD Ryzen 3 3250U requires `batch_size <= 16`. Iteration execution scripts must explicitly pass `--batch_size 16` or `--batch_size 8`.
3. **Sequential vs Single-Turn Model Compatibility**: Checkpoints produced by `train_benchmark.py` must either be loaded into `ReasoningModel` directly or `run_eval_benchmarks.py` must be adapted to strip/map `base_model.` prefixes.

---

## 4. Conclusion

1. **Baseline Metrics Fully Characterized**:
   - Iteration 1 Diagnostic (Slot Cosine): Current baseline = **0.9985** (assigned), **0.9999** (inter-slot). Target: **< 0.5**.
   - Iteration 2 Diagnostic (Workspace Flip Rate): Current baseline = **0.0%** (0 / 500 flips). Target: **> 10%**.
   - Iteration 3 Diagnostic (Write Gate): Current baseline write gate is uncalibrated or collapsed. Target: **Mean write gate in [0.1, 0.4]**.
   - Iteration 4 Benchmark Accuracy: Current baseline = **48.0% - 52.0%** (chance majority guessing). Target: **>= 85%** on ProntoQA depth 3.
2. **Infrastructure & Environment Verified**:
   - Environment is CPU-only PyTorch (2.15.0+cpu) on Windows / PowerShell.
   - The test suite (`pytest`) runs in 15.55s with 164 passing tests.
   - All benchmarks and datasets are available locally in `DATA/` (`PROSQA`, `generated_ood_data`, `CLUTRR`).
3. **Isolated Directory Structure for Iterations**:
   To comply with Requirement R1 and Acceptance Criteria, each iteration must save artifacts into an isolated directory `results/iteration_N/` with:
   - `iteration_report.md`: Documenting hypothesis, architectural change, training logs, before/after comparison table, and diagnostic target verification.
   - `config.yaml`: Frozen snapshot of the configuration used.
   - `vocab.pt`: Token vocabulary.
   - `best.pt` & `last.pt`: Saved model checkpoints.
   - `metrics.json` & `metrics.csv`: Full training trajectory.
   - `diagnostic_before.json` & `diagnostic_after.json`: Verifiable evidence of the diagnostic metric before and after the iteration.

---

## 5. Verification Method

### 5.1 Test Suite Verification
Run pytest from the project root:
```powershell
pytest
```
*Expected Result*: 164 passed, 10 skipped in ~16s.

### 5.2 Reproduce Baseline Slot Cosine Similarity
Run the encoding preservation diagnostic:
```powershell
python scripts/diagnose_encoding_preservation.py
```
*Expected Result*: Assigned CosSim $\approx 0.9985$, Contrast $\le -0.0002$, Top-1 Retrieval $\approx 24.32\%$ for N=8.
Inter-slot pairwise cosine similarity test:
```powershell
python -c "import torch, torch.nn.functional as F; from src.models.encoder import Encoder; vocab = torch.load('results/prosqa_cond_B/vocab.pt', weights_only=False); enc = Encoder(len(vocab.fact_types)+2, len(vocab.entities)+2, len(vocab.keys)+2, len(vocab.ops)+2, 16, 32, 8, routing='positional'); ckpt = torch.load('results/prosqa_cond_B/best.pt', weights_only=False); st = {k.replace('encoder.', ''): v for k, v in ckpt['model_state_dict'].items() if k.startswith('encoder.')}; enc.load_state_dict(st, strict=False); from src.data.dataset import ReasoningDataset, collate_reasoning_batch; from src.data.prontoqa_adapter import ProntoQAAdapter; dl = torch.utils.data.DataLoader(ReasoningDataset(ProntoQAAdapter().load_prosqa_from_json('DATA/PROSQA/prosqa_test.json')[:50], vocab), batch_size=16, collate_fn=collate_reasoning_batch); b = next(iter(dl)); V = enc(b['facts'], b['fact_mask']); norm = F.normalize(V, dim=-1); cos = torch.einsum('bnd,bmd->bnm', norm, norm); eye = torch.eye(8).bool(); print('Mean off-diagonal slot cosine:', cos[:, ~eye].mean().item())"
```
*Expected Result*: Off-diagonal slot cosine $\approx 0.999877$.

### 5.3 Reproduce Baseline Workspace Intervention Flip Rate
Run the workspace intervention diagnostic:
```powershell
python scripts/diagnose_workspace_intervention.py
```
*Expected Result*: Clean accuracy 48.00%, Flips = 0 (0.0% flip rate) across zero, shuffle, noise, and block_read.

### 5.4 Invalidation Conditions
- If `diagnose_encoding_preservation.py` yields slot cosine $< 0.5$ on `results/prosqa_cond_B`, this baseline assessment is invalidated.
- If `diagnose_workspace_intervention.py` yields flip rate $> 10\%$ on `results/prosqa_cond_B`, the decoder detachment finding is invalidated.
- If `pytest` fails on clean repository checkouts, the test harness assessment is invalidated.
