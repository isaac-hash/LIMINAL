# E2: E2_DAG_ONLY Ablation Report

## 1. Variable State
- **dag_filtered**: True
- **curriculum**: False
- **bidirectional**: False
- **query_readout**: False

## 2. Results
| Subset | Samples | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 3 Overall** | 500 | **50.00%** | [45.80%, 54.60%] | 50.00% | 100.00% / 0.00% |
| ↳ Exact 202 | 202 | **49.01%** | [42.08%, 55.94%] | 50.00% | 100.00% / 0.00% |
| ↳ Truncated 298 | 298 | **50.67%** | [45.30%, 56.05%] | 50.00% | 100.00% / 0.00% |

## 3. Contribution Analysis
- Baseline Accuracy (all 4 False): 52.48%
- This Component Alone: **50.00%**
- Net Individual Impact: **-2.48%**
