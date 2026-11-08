# E4: E4_BIDIR_ONLY Ablation Report

## 1. Variable State
- **dag_filtered**: False
- **curriculum**: False
- **bidirectional**: True
- **query_readout**: False

## 2. Results
| Subset | Samples | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 3 Overall** | 500 | **50.00%** | [45.40%, 54.20%] | 50.00% | 0.00% / 100.00% |
| ↳ Exact 202 | 202 | **50.99%** | [44.06%, 57.92%] | 50.00% | 0.00% / 100.00% |
| ↳ Truncated 298 | 298 | **49.33%** | [43.95%, 54.70%] | 50.00% | 0.00% / 100.00% |

## 3. Contribution Analysis
- Baseline Accuracy (all 4 False): 52.48%
- This Component Alone: **50.00%**
- Net Individual Impact: **-2.48%**
