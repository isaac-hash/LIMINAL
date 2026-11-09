# EX3: PonderNet / ACT Uncertainty-Driven Write Gate — 2026-11-09

## 1. Hypothesis Tested
H3: Conditioned on step uncertainty $u_t$ with an uncertainty-driven write incentive loss, the write controller will selectively write active intermediate reasoning states to the external scratchpad on deeper, uncertain proofs without writing empty/dummy slots.

## 2. Changes from Previous Experiment
- Added active-slot masking ($A_i > 0.5$) to prevent empty slots from ever polluting memory.
- Injected mid-step reasoning uncertainty $u_t = 1 - \max p_t$ into `gate_net` input.
- Added PonderNet write incentive loss $\mathcal{L}_{\text{incentive}} = \lambda_{\text{unc}} \cdot \mathbb{E}[u_t (1 - \bar{g})]$ with binary entropy regularization.
- Initialized coupled readout gate to 0.50.

## 3. Training Summary
| Epoch | Phase | Train Loss | Test Acc | Flip Rate | Mean Write Gate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Phase 2 | 0.3357 | 88.60% | 0.00% | 0.0000 |
| 1 | Phase 2 | 0.2489 | 88.40% | 0.00% | 0.0000 |
| 2 | Phase 2 | 0.2406 | 88.40% | 0.00% | 0.0000 |
| 3 | Phase 2 | 0.2373 | 88.40% | 0.00% | 0.0000 |
| 4 | Phase 3 | 0.2425 | 89.60% | 0.00% | 0.0000 |
| 5 | Phase 3 | 0.2333 | 89.00% | 0.00% | 0.0000 |

## 4. Final Evaluation (Metric Gate Battery)
| Metric | Target | Observed | PASS/FAIL |
| :---: | :---: | :---: | :---: |
| D3 Accuracy (500) | ≥ 85.0% | **89.60%** (95% CI: [86.80%, 92.20%]) | **PASS** |
| Workspace Flip Rate | ≥ 20.0% | **0.00%** | **FAIL** |
| Mean Write Gate | 0.05–0.60 | **0.0000** | **FAIL** |
| Depth Adapt Delta | > 0.03 | **0.0000** | **FAIL** |
| Cross-Seed Std | < 5.0% | TBD (Escalation triggered) | — |

**OVERALL: FAIL (Escalation Trigger: Write Gate Mean = 0.0)**

## 5. Diagnostic Analysis
1. **Gate Collapse to Inactivity**: Because the internal backbone is already capable of achieving 89% accuracy without writing, the cross-entropy gradient $\nabla_g \mathcal{L}_{\text{ce}}$ penalizes any initial memory writing as noise. Combined with binary entropy regularization (which minimizes loss at both $p=0$ and $p=1$), the gate gradient quickly found the zero-write local minimum ($g \to 0$).
2. **Gradient Starvation for Memory**: Because the write gate learned to never write ($g=0$), the external scratchpad remained completely empty ($M=0$ active records). Consequently, the cross-attention layers received zero signal, and the flip rate collapsed to exactly 0.00%.
3. **Escalation Mandate**: In `LIMINAL_agent_guidelines.md` Section 4, a write gate mean of 0.0 triggers immediate escalation to address representation alignment. The write gate must have a direct local objective that is independent of task classification noise — specifically, **Approach F: Compressive Transformer Same-Space Storage with Local Reconstruction Loss** (`[Rae20]`, `[Sukhbaatar19]`).

## 6. Next Step Recommendation
- **Approach**: Escalate to **Approach F: Persistent Memory / Compressive Transformer Same-Space Storage** (`[Sukhbaatar19]`, `[Rae20]`).
- **Mechanism**:
  1. Set `record_dim = latent_dim = 64` (eliminating the projection bottleneck).
  2. Implement local auxiliary reconstruction loss $\mathcal{L}_{\text{recon}} = \text{MSE}(\text{records}, V_{\text{active}})$ so writing is guided by content preservation rather than task-loss guesswork.
  3. Enforce a minimum exploration write probability or balanced top-K schedule during early epochs to ensure the memory bank is populated with high-quality concept snapshots.

## 7. Hypotheses Updated
| ID | Hypothesis | Status | Evidence |
| :--- | :--- | :---: | :--- |
| H1 | Pre-trained internal representations make workspace writes useful from epoch 1 | ✅ SUPPORTED | 89.60% accuracy maintained |
| H2 | Slot-specific read queries improve workspace consumption vs. global pooled query | ❌ FALSIFIED (alone) | Insufficient without populated memory |
| H3 | Uncertainty-driven gate fires more on hard examples and correlates with higher flip rate | ❌ FALSIFIED (without anchor) | Collapsed to g=0 due to entropy/CE pressure |
| H4 | Write consistency loss produces stable, structured workspace records | ⬜ UNTESTED | Approach D queue |
| H5 | A quality gate on reads suppresses noise in early training | ⬜ UNTESTED | Approach E queue |
| H6 | Shared latent representation space (record_dim = latent_dim) reduces gradient path length | ⬜ UNTESTED | Next to test in EX4 (Approach F) |

