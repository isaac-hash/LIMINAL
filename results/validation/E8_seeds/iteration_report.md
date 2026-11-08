# E8: Cross-Seed Reliability Report

## 1. Executive Summary
- **Seeds Evaluated**: 42, 123, 777
- **Mean Depth 3 Accuracy**: **87.33% \pm 0.84%**
- **Gate Criterion**: Standard deviation across seeds < 3.0 percentage points.
- **Verdict**: **PASS** (Actual $\sigma = 0.84$ percentage points).

## 2. Per-Seed Results
| Seed | Overall Depth 3 | 95% Bootstrap CI | Exact 202 Acc | Truncated 298 Acc | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | **88.20%** | [85.20%, 91.00%] | 83.17% | 91.61% | 88.20% | 88.40% / 88.00% |
| **123** | **87.60%** | [84.60%, 90.41%] | 83.17% | 90.60% | 87.60% | 87.20% / 88.00% |
| **777** | **86.20%** | [83.20%, 89.20%] | 81.68% | 89.26% | 86.20% | 83.20% / 89.20% |

## 3. Reliability Analysis
1. **Low Variance Across Initialisations**:
   - The standard deviation of 0.84 percentage points demonstrates that the multi-hop reasoning capability is robust to random weight initialization and data shuffling order.
2. **Reproducibility Confirmed**:
   - Every evaluated seed achieves accuracy substantially exceeding the 85.0% threshold on Depth 3, confirming the finding is reliable.
