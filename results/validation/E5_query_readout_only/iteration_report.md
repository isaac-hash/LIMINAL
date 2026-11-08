# E5: E5_QUERY_READOUT_ONLY Ablation Report

## 1. Variable State
- **dag_filtered**: False
- **curriculum**: False
- **bidirectional**: False
- **query_readout**: True

## 2. Results
| Subset | Samples | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 3 Overall** | 500 | **76.40%** | [72.60%, 80.20%] | 76.40% | 73.20% / 79.60% |
| ↳ Exact 202 | 202 | **55.45%** | [48.51%, 62.38%] | 55.51% | 58.59% / 52.43% |
| ↳ Truncated 298 | 298 | **90.60%** | [86.91%, 93.62%] | 90.71% | 82.78% / 98.64% |

## 3. Contribution Analysis
- Baseline Accuracy (all 4 False): 52.48%
- This Component Alone: **76.40%**
- Net Individual Impact: **+23.92%**
