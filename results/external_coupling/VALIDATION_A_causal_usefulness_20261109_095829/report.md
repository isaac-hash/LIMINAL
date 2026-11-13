# Validation A: Causal Usefulness of External Workspace

**Timestamp**: 20261109_095829  
**Experiment**: 6-condition intervention analysis on 500 D3 test examples  
**Model**: EX_FINAL seed_42 checkpoint  
**Reference**: [Jain&Wallace19], [Zeiler&Fergus14], [Lipton18]

## Summary

| Condition | Accuracy | Net Δ | C→I | I→C | Flip Rate vs Baseline |
|-----------|----------|-------|-----|-----|-----------------------|
| normal | 86.00% | +0.00% | 0 | 0 | 0.00% |
| zeroed | 49.40% | -36.60% | 211 | 28 | 47.80% |
| shuffled | 86.00% | +0.00% | 0 | 0 | 0.00% |
| random_matched | 65.80% | -20.20% | 125 | 24 | 29.80% |
| incorrect_trace | 87.20% | +1.20% | 6 | 12 | 3.60% |
| corrupt_restore | 86.00% | +0.00% | 0 | 0 | 0.00% |

## Key Interpretive Distinctions

### Zeroed vs Matched-Random
- Zeroed delta: -36.60% | Random-matched delta: -20.20%
- If zeroed delta >> random delta: flips are structural (decoder input collapses), not semantic.
- If both degrade similarly: workspace content is genuinely semantically important.

### Corrupt + Restore
- Predictions after restoring correct records match baseline: True
- This confirms the forward pass is deterministic and no hidden state is maintained.

## Verdict
**MIXED: Partial causal relationship. See per-condition details.**

## Scientific Implications
Mixed or decorative result — further investigation needed.

## Next Steps
1. If STRUCTURAL_ARTIFACT: Redesign decoder to test matched-random vs. correct separately
2. If GENUINE_DEPENDENCE: Run Validation B (adaptive selection controls) to test *whether learned selection is necessary*
3. Run Validation D (multi-seed) to establish statistical robustness
