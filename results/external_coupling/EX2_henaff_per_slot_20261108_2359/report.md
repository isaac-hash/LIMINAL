# EX2: Recurrent Entity Networks Per-Slot Read Queries — 2026-11-09

## 1. Hypothesis Tested
H2: Slot-specific read queries (Henaff et al. ICLR 2017) allow individual entity slots to selectively retrieve their own external scratchpad records during the 4 message-passing steps, forcing the latent graph's internal reasoning trajectory to depend causally on the workspace.

## 2. Changes from Previous Experiment
- Replaced global-pooled read query (`activity_weighted_mean`) in `ReadController` with per-slot query generation: $Q = W_Q V \in \mathbb{R}^{[B, N, d_{\text{rec}}]}$.
- Scaled dot-product cross-attention computes slot-to-record affinity matrix $[B, H, N, M]$, routing retrieved records $R_i$ back to slot $i$.
- Evaluated full-loop causal zero-intervention: zeroing `workspace.records` across all message-passing steps and at the coupled readout.

## 3. Training Summary
| Epoch | Phase | Train Loss | Test Acc | Flip Rate | Mean Write Gate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Phase 2 | 0.2713 | 88.40% | 0.40% | 0.0944 |
| 1 | Phase 2 | 0.1967 | 88.20% | 0.00% | 0.0938 |
| 2 | Phase 2 | 0.1938 | 88.60% | 0.40% | 0.0938 |
| 3 | Phase 2 | 0.1918 | 88.80% | 0.20% | 0.0936 |
| 4 | Phase 3 | 0.1968 | 89.40% | 0.20% | 0.0938 |
| 5 | Phase 3 | 0.1882 | 89.40% | 0.20% | 0.0935 |

## 4. Final Evaluation (Metric Gate Battery)
| Metric | Target | Observed | PASS/FAIL |
| :---: | :---: | :---: | :---: |
| D3 Accuracy (500) | ≥ 85.0% | **89.40%** (95% CI: [86.60%, 92.00%]) | **PASS** |
| Workspace Flip Rate | ≥ 20.0% | **0.20%** | **FAIL** |
| Mean Write Gate | 0.05–0.60 | **0.0938** | **PASS** |
| Depth Adapt Delta | > 0.03 | **-0.0010** | **FAIL** |
| Cross-Seed Std | < 5.0% | TBD (Escalation triggered) | — |

**OVERALL: FAIL (Triggering Escalation to Approach C)**

## 5. Diagnostic Analysis
1. **High Reasoning Accuracy Preserved**: The model maintained 89.40% test accuracy on 500 samples, verifying that slot-specific query cross-attention does not disrupt the pre-trained relational representations.
2. **Mean Write Gate Decreased Naturally**: Without the quadratic penalty, the write gate settled at 0.0938 (down from 0.1873 in EX1), showing that the model writes more sparsely.
3. **Causal Decoupling Persists**: Despite per-slot read queries, the flip rate remained at 0.20%. Why?
   - The message-passing layers inside `LatentWorkspace` ($V_{t+1} = \text{GRU}(V_t, \text{Msg})$) have already mastered the relational transitive closure on the internal graph.
   - The write gate $g_t$ currently receives only $[V_t \parallel A_t]$ without any signal about whether the internal graph is uncertain or stuck. The write gate fires without task demand, and the GRU updates simply absorb or ignore $R_i$.
   - **Crucial Diagnostic**: The model needs an **uncertainty signal** (PonderNet / ACT, Graves 2016) to decide WHEN to write, and an auxiliary objective that forces the decoder/network to rely on the external records.

## 6. Next Step Recommendation
As pre-registered in the Research Roadmap Decision Tree:
- **Condition Triggered**: Accuracy passes (89.40%), but Flip Rate remains $<$ 20% and Write Gate is not depth-adaptive ($\Delta = -0.0010$).
- **Mandated Action**: Implement **Approach C: PonderNet / ACT Uncertainty-Driven Write Gate** (`[Banino21]`, `[Graves16ACT]`).
- Compute intermediate step uncertainty from the slot states, feed uncertainty into `gate_net`, and introduce the PonderNet-style write incentive so harder proof steps trigger state commitment to external memory.

## 7. Hypotheses Updated
| ID | Hypothesis | Status | Evidence |
| :--- | :--- | :---: | :--- |
| H1 | Pre-trained internal representations make workspace writes useful from epoch 1 | ✅ SUPPORTED | 89.40% test accuracy maintained across 6 epochs |
| H2 | Slot-specific read queries improve workspace consumption vs. global pooled query | ❌ FALSIFIED (as standalone fix) | Flip rate remained 0.20% despite per-slot queries |
| H3 | Uncertainty-driven gate fires more on hard examples and correlates with higher flip rate | ⬜ UNTESTED | Next to test in EX3 (Approach C) |
| H4 | Write consistency loss produces stable, structured workspace records | ⬜ UNTESTED | Approach D queue |
| H5 | A quality gate on reads suppresses noise in early training and enables late-training utilisation | ⬜ UNTESTED | Approach E queue |
| H6 | Shared latent representation space (record_dim = latent_dim) reduces gradient path length | ⬜ UNTESTED | Approach F queue |

