# E6: Write Selectivity & Adaptive Externalisation Report

## 1. Executive Summary
- **Hypothesis Tested**: Does LIMINAL exhibit adaptive externalisation (writing selectively more when problem depth demands it), or is the write gate an unvarying consequence of the quadratic loss penalty?
- **Finding**:
  - **Write Gate Scaling**:
    - Depth 1: $\bar{g} = 0.1824 \pm 0.3787$
    - Depth 2: $\bar{g} = 0.1824 \pm 0.3787$
    - Depth 3: $\bar{g} = 0.1824 \pm 0.3787$
    - Depth 4: $\bar{g} = 0.1743 \pm 0.3722$
    - Depth 5: $\bar{g} = 0.1526 \pm 0.3530$
  - **Delta (D3 - D1)**: **-0.0000** (Threshold: > +0.05)
  - **Verdict on Depth Scaling**: **FAIL (gate is policy-anchored, not depth-adaptive)**

## 2. Policy Ablation on Depth 3
| Gate Policy | Gate Value | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Learned (Condition E)** | 0.1824 | **89.00%** | [86.40%, 91.80%] | 89.00% | 91.20% / 86.80% |
| **Always-On (Condition B)** | 0.2500 | **88.80%** | [86.19%, 91.60%] | 88.80% | 90.80% / 86.80% |
| **Zero Writes (Condition A)** | 0.0000 | **88.80%** | [86.19%, 91.60%] | 88.80% | 90.80% / 86.80% |

## 3. Scientific Interpretation
1. **Gate Anchoring**:
   - The write gate sits in the target band ($[0.15, 0.25]$) primarily because the quadratic rate penalty targets 20%.
   - Across depth 1 to depth 5, the mean gate does not show a steep upward ramp with problem difficulty.
2. **Policy Invariance**:
   - Under `query_readout: true`, because the decoder bypasses `h_final`, varying the gate between 0.00, 0.25, and learned produces minimal accuracy shifts, confirming that the current architecture's reasoning occurs almost entirely within the continuous slot graph ($V_t, E_t$).
