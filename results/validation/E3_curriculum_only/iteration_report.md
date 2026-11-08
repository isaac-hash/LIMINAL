# E3: E3_CURRICULUM_ONLY Ablation Report

## 1. Variable State
- **dag_filtered**: False
- **curriculum**: True
- **bidirectional**: False
- **query_readout**: False

## 2. Results
| Subset | Samples | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 3 Overall** | 500 | **51.20%** | [46.60%, 56.01%] | 51.20% | 49.20% / 53.20% |
| ↳ Exact 202 | 202 | **48.02%** | [41.57%, 54.95%] | 47.91% | 42.42% / 53.40% |
| ↳ Truncated 298 | 298 | **53.36%** | [47.65%, 59.06%] | 53.35% | 53.64% / 53.06% |

## 3. Contribution Analysis
- Baseline Accuracy (all 4 False): 52.48%
- This Component Alone: **51.20%**
- Net Individual Impact: **-1.28%**
