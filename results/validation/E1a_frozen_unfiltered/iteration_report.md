# E1a: Frozen Checkpoint Unfiltered Evaluation Report

## 1. Executive Summary
- **Model Evaluated**: `results/iteration_4/best.pt` (trained on filtered curriculum).
- **Test Condition**: `dag_filtered=False` (100% of facts and distractors presented to the model; no reachability filtering).
- **Average Facts per Sample**: **111.9** (vs. 64.6 in filtered data; +73.4% distractor facts).
- **Source-Code Leakage Audit**: **PASS** (Zero leakage found in `prontoqa_adapter.py`).

## 2. Accuracy Comparison: Filtered vs. Unfiltered (Frozen Checkpoint)
| Proof Depth | Samples | Filtered Acc (Iter 4) | Unfiltered Acc (Frozen) | 95% Bootstrap CI | Fact Count (Mean +/- Std) | Active Slots |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 1** | 500 | 85.60% | **55.60%** | [51.00%, 59.80%] | 111.9 +/- 14.5 | 13.6 / 16 |
| **Depth 2** | 500 | 91.60% | **66.20%** | [61.80%, 70.00%] | 111.9 +/- 14.5 | 13.6 / 16 |
| **Depth 3 (All)** | 500 | 89.00% | **60.60%** | [56.40%, 64.80%] | 111.9 +/- 14.5 | 13.6 / 16 |
| ↳ Exact 202 | 202 | 84.16% | **56.93%** | [50.50%, 63.87%] | 113.2 +/- 15.4 | 13.6 / 16 |
| ↳ Truncated 298 | 298 | 92.28% | **63.09%** | [57.05%, 68.79%] | 111.1 +/- 13.8 | 13.6 / 16 |
| **Depth 4** | 298 | 87.58% | **60.74%** | [55.37%, 65.77%] | 111.1 +/- 13.8 | 13.6 / 16 |
| **Depth 5** | 81 | 82.72% | **54.32%** | [43.21%, 64.20%] | 111.7 +/- 14.0 | 13.9 / 16 |

## 3. Source-Code Leakage Audit Findings
1. **Check 1 (Seed isolation)**: `visited = {root_name}`. BFS is seeded **only** from the query subject. (PASSED)
2. **Check 2 (Target isolation)**: `target_name` does not appear in the seed or traversal queue. (PASSED)
3. **Check 3 (Negative target isolation)**: `neg_target_name` is appended directly to `relevant` without any reachability check. (PASSED)
4. **Check 4 (Label isolation)**: Ground truth is determined strictly by balanced 50/50 option ordering (`opt0 == target_name`), independent of reachability. (PASSED)

Conclusion: Preprocessing **does not expose the answer** or pre-compute the label.
