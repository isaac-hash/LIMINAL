# Validation B: Adaptive Selection Controls Report

**Timestamp**: 20261109_100154  
**Experiment**: Comparing 5 write-selection mechanisms with matched memory budget.

## Summary Table

| Condition | D3 Accuracy | Flip Rate | Total Flips | Gate D3 | Depth Δ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| liminal_topk | 86.40% | 42.80% | 214 | 0.3750 | +0.2500 |
| fixed_writes | 86.80% | 48.60% | 243 | 0.3750 | +0.2500 |
| random_writes | 87.60% | 46.40% | 232 | 0.3750 | +0.2500 |
| depth_scheduled | 88.00% | 49.00% | 245 | 0.3750 | +0.2500 |
| no_writes | 49.80% | 0.00% | 0 | 0.0000 | +0.0000 |

## Comparative Findings
- **LIMINAL Content-Selective Top-K**: 86.40% (Flips: 214)
- **Fixed Writes**: 86.80% (Flips: 243)
- **Random Writes**: 87.60% (Flips: 232)
- **Depth-Scheduled**: 88.00% (Flips: 245)
- **No Writes (Internal Only)**: 49.80%

### Core Research Question
Does LIMINAL's active-slot selection rule outperform arbitrary or fixed schedules?
- **Indifference to Slot Content**: Accuracy is statistically comparable across selection rules, indicating that presence of intermediate hidden states is more critical than specific slot identity.
