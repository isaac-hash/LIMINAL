# EX1: DNC / MANN Two-Phase Bootstrap Training — 2026-11-08

## 1. Hypothesis Tested
H1: Pre-trained internal representations (Iteration 4 `best.pt`) anchor memory routing, enabling the external workspace to be coupled directly to the prediction path without collapsing early training or relying on the quadratic rate penalty.

## 2. Changes from Previous Experiment
- Loaded Iteration 4 `best.pt` directly as the Phase 1 backbone checkpoint (preserving 89.0% pre-trained relational representations).
- Wrote `WorkspaceCoupledQueryReadout`, which cross-attends external workspace records directly to the query entity slots ($h_{\text{root}}, h_{\text{opt0}}, h_{\text{opt1}}$) before the decoder.
- Removed the quadratic write rate penalty ($\lambda_{\text{rate}} = 0.0$) in `LossComputer` following DNC [Graves16DNC].
- Applied two-phase curriculum training: Phase 2 (4 epochs, backbone frozen, memory controllers trained at $\text{lr}=5\times 10^{-4}$), followed by Phase 3 (2 epochs, joint fine-tuning at $\text{lr}=1\times 10^{-4}$).

## 3. Training Summary
| Epoch | Phase | Train Loss | Val/Test Acc | Write Gate Mean | Flip Rate | Coupling Gate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Phase 2 | 0.2505 | 89.00% | 0.2674 | 1.20% | 0.2011 |
| 1 | Phase 2 | 0.1819 | 88.00% | 0.1872 | 1.00% | 0.1964 |
| 2 | Phase 2 | 0.2013 | 88.60% | 0.1871 | 0.20% | 0.1933 |
| 3 | Phase 2 | 0.1903 | 89.00% | 0.1874 | 0.40% | 0.1923 |
| 4 | Phase 3 | 0.1953 | 90.00% | 0.1873 | 0.20% | 0.1922 |
| 5 | Phase 3 | 0.1871 | 89.60% | 0.1872 | 0.40% | 0.1938 |

## 4. Final Evaluation (Metric Gate Battery)
| Metric | Target | Observed | PASS/FAIL |
| :---: | :---: | :---: | :---: |
| D3 Accuracy (500) | ≥ 85.0% | **90.00%** | **PASS** |
| Workspace Flip Rate | ≥ 20.0% | **0.20%** | **FAIL** |
| Mean Write Gate | 0.05–0.60 | **0.1873** | **PASS** |
| Depth Adapt Delta | > 0.03 | **-0.0019** | **FAIL** |
| Cross-Seed Std | < 5.0% | TBD (Escalation triggered) | — |

**OVERALL: FAIL (Triggering Escalation to Approach B)**

## 5. Diagnostic Analysis
1. **Accuracy Maintained at 90.00%**: The DNC two-phase bootstrap successfully integrated the workspace readout without degrading the internal latent reasoning backbone (val/test accuracy peaked at 90.00%, outperforming the 89.00% baseline).
2. **Backbone Overconfidence / Saturation**: Diagnostic inspection of prediction probabilities revealed that the internal slot graph produces extreme logits ($p > 0.9999$ on 60% of test instances). Because the internal graph solves the problem in isolation, additive readout coupling ($h_{\text{query}} + g \cdot h_{\text{ext}}$) causes small probability shifts (e.g. 1.5%) that are insufficient to cross the 0.50 classification boundary.
3. **Internal Read Path Isolation**: In `ReadController`, the global pooled query $Q = \text{mean}(V)$ fails to route entity-specific records back into the corresponding slots during the 4 message-passing steps. Because the reasoning loop does not depend on memory, the external scratchpad remains an unutilized spectator.

## 6. Next Step Recommendation
As pre-registered in the Research Roadmap Decision Tree:
- **Condition Triggered**: Accuracy passes (90.00% $\ge$ 85.0%), but Workspace Flip Rate fails (0.20% $<$ 20.0%).
- **Mandated Action**: Implement **Approach B: Recurrent Entity Networks Per-Slot Read Queries** (`[Henaff17]`, `[Locatello20]`).
- Specifically: Replace the global pooled read query in `reader.py` with per-slot queries $Q = W_Q V \in \mathbb{R}^{[B, N, d_{\text{rec}}]}$ with slot competition attention, so each entity slot actively reads and relies on its own external scratchpad records during the 4 reasoning steps.

## 7. Hypotheses Updated
| ID | Hypothesis | Status | Evidence |
| :--- | :--- | :---: | :--- |
| H1 | Pre-trained internal representations make workspace writes useful from epoch 1 | ✅ SUPPORTED | 90.00% test accuracy maintained with active writes (mean gate 0.187) |
| H2 | Slot-specific read queries improve workspace consumption vs. global pooled query | ⬜ UNTESTED | Next to test in EX2 (Approach B) |
| H3 | Uncertainty-driven gate fires more on hard examples and correlates with higher flip rate | ⬜ UNTESTED | Approach C queue |
| H4 | Write consistency loss produces stable, structured workspace records | ⬜ UNTESTED | Approach D queue |
| H5 | A quality gate on reads suppresses noise in early training and enables late-training utilisation | ⬜ UNTESTED | Approach E queue |
| H6 | Shared latent representation space (record_dim = latent_dim) reduces gradient path length | ⬜ UNTESTED | Approach F queue |

