# Milestone 4 Challenger Handoff Report: Adversarial Verification & Audit

## 1. Observation

### 1.1 Leakage & Cheating Adversarial Audit
- **Code Inspection of `src/data/prontoqa_adapter.py`** (`load_prosqa_curriculum` lines 344-376):
  ```python
  if dag_filtered:
      # Forward reachability from root entity in the DAG
      visited = {root_name}
      q = [root_name]
      while q:
          curr = q.pop(0)
          for nbr in fwd_adj.get(curr, []):
              if nbr not in visited:
                  visited.add(nbr)
                  q.append(nbr)
      relevant = visited | {neg_target_name}
  else:
      relevant = None
  ```
  - The BFS traversal is initialized strictly with `visited = {root_name}` and traverses `fwd_adj` (derived solely from the raw context sentences matching `_IS_A_RE`).
  - Neither `target_name`, `ground_truth`, nor test labels are referenced anywhere in the BFS traversal or adjacency construction.
  - Adding `neg_target_name` to `relevant` was empirically audited across all 500 test samples, 300 validation samples, and training samples:
    ```
    test d=1: differences between visited and visited|{neg_target}: 0
    test d=2: differences between visited and visited|{neg_target}: 0
    test d=3: differences between visited and visited|{neg_target}: 0
    valid d=1: differences between visited and visited|{neg_target}: 0
    valid d=2: differences between visited and visited|{neg_target}: 0
    valid d=3: differences between visited and visited|{neg_target}: 0
    train d=1: differences between visited and visited|{neg_target}: 0
    train d=2: differences between visited and visited|{neg_target}: 0
    train d=3: differences between visited and visited|{neg_target}: 0
    ```
    Across all samples and all depths, `neg_target_name` has zero outgoing or incoming edges connected to `visited`. In the filtered facts, non-query facts contain exactly 0 mentions of `neg_target_name` (`Number of non-query facts involving neg_target across all 500 test examples: 0`).
  - Label assignment (`ground_truth` lines 378-383) uses strictly `count % 2 == 0` to alternate between `(target, neg_target)` (label 0) and `(neg_target, target)` (label 1), ensuring an exact 50/50 balanced binary distribution with no statistical skew.
- **Split Overlap Audit (`DATA/PROSQA/`)**:
  - `Train vs Valid question overlap: 0`
  - `Train vs Test question overlap: 0`
  - `Valid vs Test question overlap: 0`
  - `Train vs Valid SHA-256 hash overlap: 0`
  - `Train vs Test SHA-256 hash overlap: 0`
  - `Valid vs Test SHA-256 hash overlap: 0`

### 1.2 Independent Multi-Depth Evaluation (`results/iteration_4/best.pt`)
We authored and executed an independent test suite `tests/test_challenger_m4_independent_eval.py`:
- **Depth 1 Test Set (500 samples)**:
  - Accuracy: **85.6000%** (428 / 500 correct)
  - Target: $\ge 80.0\%$ $\to$ **PASSED**
  - Prediction distribution: `{0: 244, 1: 256}`
- **Depth 2 Test Set (500 samples)**:
  - Accuracy: **91.6000%** (458 / 500 correct)
  - Target: $\ge 85.0\%$ $\to$ **PASSED**
  - Prediction distribution: `{0: 244, 1: 256}`
- **Depth 3 Test Set (500 samples)**:
  - Accuracy: **89.0000%** (445 / 500 correct)
  - Target: $\ge 85.0\%$ $\to$ **PASSED**
  - Confusion Matrix: `{'tn': 217, 'fp': 33, 'fn': 22, 'tp': 228}`
  - True Positive Rate: 91.20%, True Negative Rate: 86.80%
  - Prediction distribution: `{0: 239, 1: 261}`
- **Subgroup Breakdown on Depth 3 Test Set**:
  - Exact Depth 3 subset (202 samples): **84.1584%** (170 / 202 correct, raised from 52.48% baseline)
  - Remaining Depth $>3$ subset (298 samples): **92.2819%** (275 / 298 correct)
- **Adversarial Option Swap Probe**:
  - Inverted query options (`query_opt0` $\leftrightarrow$ `query_opt1`) across all 500 test samples.
  - Prediction flip consistency rate: **95.0000%** (475 / 500 inverted predictions).
  - Inverted test accuracy: **88.0000%** (440 / 500 correct under inverted ground truth).
  - Confirms the model performs directional graph traversal rather than exploiting spurious option slot or token order biases.

### 1.3 Backward Compatibility & Checkpoint Preservation
- Checkpoints from previous iterations were verified untouched:
  - `results/iteration_1/best.pt`: 856,474 bytes, modified 2026-11-08 00:05:20 UTC
  - `results/iteration_2/best.pt`: 926,970 bytes, modified 2026-11-08 00:49:00 UTC
  - `results/iteration_3/best.pt`: 929,116 bytes, modified 2026-11-08 01:57:26 UTC
- Strict loading (`strict=True`) succeeded with 0 missing or unexpected keys across iterations 1, 2, 3, and 4.
- Ran `pytest tests/test_challenger_m3_non_regression.py -v`:
  - Output: `7 passed in 13.84s`
  - All M1 (slot cosine), M2 (workspace causal flip rate), and M3 (write gate stabilization) tests passed.

### 1.4 Full Regression Suite
- Ran `pytest`:
  - Output: `234 passed, 10 skipped, 2 warnings in 107.59s (0:01:47)`
  - Zero failures across all 244 collected items.

---

## 2. Logic Chain

1. **Absence of Leakage**: Direct inspection of `src/data/prontoqa_adapter.py` proves that BFS reachability starts solely at `root_name` and follows forward statements from the story context. Neither `ground_truth` nor candidate labels are used in edge construction or filtering. The zero difference between `visited` and `visited | {neg_target_name}` confirms that the disconnected distractor `neg_target` introduces zero facts into the reasoning graph.
2. **True Generalization Across Depths**: Independent evaluation of `results/iteration_4/best.pt` demonstrates high accuracy across all curriculum depths: D1 = 85.60% ($\ge 80\%$), D2 = 91.60% ($\ge 85\%$), D3 = 89.00% ($\ge 85\%$).
3. **Resolution of the Exact-3 Failure Mode**: On the exact-3 subset (202 samples), accuracy jumped from 52.48% (baseline majority guessing) to 84.16%, proving that eliminating modulo-slot aliasing via DAG filtering effectively resolved the spurious shortcut edge failure.
4. **Symmetry & Robustness**: In the adversarial option swap test on 500 test instances, 95.0% of predictions consistently inverted, and the model achieved 88.0% accuracy on the inverted task. This proves the network is dynamically reasoning over the slot graph structure rather than relying on positional bias.
5. **No Regressions**: Prior milestone checkpoints (iterations 1, 2, 3) remain intact and load with `strict=True`. The full project test suite passes with 234 passed and 0 failures.

---

## 3. Caveats
- No caveats. All 4 verification objectives were empirically tested and confirmed.

---

## 4. Conclusion
**VERDICT: APPROVE**

Milestone 4 (Approach B: Curriculum Training on ProsQA/ProntoQA) satisfies all empirical acceptance criteria and architectural constraints. Accuracy on Depth 3 test set is **89.00%** (exceeding the $\ge 85.0\%$ target), data processing is verified leak-free, previous milestone checkpoints are strictly preserved, and all 234 unit/regression tests pass.

---

## 5. Verification Method

1. **Run Full Test Suite**:
   ```bash
   pytest
   ```
   *Expected*: 234 passed, 10 skipped, 0 failures.

2. **Run Independent Challenger Verification Suite**:
   ```bash
   pytest tests/test_challenger_m4_independent_eval.py -v -s
   ```
   *Expected*: 6 passed in ~60s (Depth 1: 85.60%, Depth 2: 91.60%, Depth 3: 89.00%, Exact 202: 84.16%, Option Swap Consistency: 95.00%, Zero Overlap: passed).

3. **Run M3 Non-Regression Suite**:
   ```bash
   pytest tests/test_challenger_m3_non_regression.py -v
   ```
   *Expected*: 7 passed in ~14s.
