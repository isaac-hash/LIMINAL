# Milestone 4 Explorer Synthesis & Implementation Directive

## 1. Consolidated Findings
- **Baseline Accuracy**: 52.48% on ProsQA Depth 3 ($106/202$). `results/iteration_3/best.pt` collapsed into predicting constant Class 1 for all test samples (`Counter({1: 500})`).
- **Adapter Defects in `src/data/prontoqa_adapter.py`**:
  1. Numeric edges `1 -> 2` disconnected relation slots from entity slots (`tom -> bompus`), leaving semantic slots with 0 relational edges.
  2. Question sentences created 2,184 fallback hash keys, polluting 96.85% of `vocab.keys` with out-of-vocabulary test items.
  3. Redundant fact bloat (~165-382 facts per example). Clean deduplicated parsing yields ~43 facts per example (74% reduction).
  4. Symmetrical invariant pooling (`readout_mode: invariant`) lacked directional comparison. Query readout (`ReasoningModel._query_readout_vector`) provides `[h_root || h_opt0 || h_opt1 || (h_root - h_opt0) || (h_root - h_opt1)]`.
- **Benchmark & Data Realities**:
  - `DATA/PROSQA/` (ProsQA) contains 17,886 train, 300 val, 500 test samples, balanced 50/50 binary classification, with 55 ontology symbols 100% shared across train, val, and test.
  - Slicing proof chains into intermediate step targets (`steps[0]` for Depth 1, `steps[1]` for Depth 2, `steps[2]` for Depth 3) paired with provably unreachable `neg_target` yields balanced 50/50 datasets across depths.
  - `DATA/generated_ood_data/` has 100% positive proof instances (zero negative labels), so an imbalanced test gives false 100% scores for collapsed models.
- **CPU Feasibility (AMD Ryzen 3 3250U)**:
  - Throughput: 103–235 samples/sec.
  - Recommended config: `latent_slots = 8`, `latent_dim = 32`, `reasoning_steps = 6`, `batch_size = 16`.
  - 12 epochs across 3 stages takes ~70–120 seconds total.
- **Curriculum Staging Architecture**:
  - Stage 1 (Depth 1): Epochs 1–4. 100% Depth 1. Learns 1-hop edge traversal and entity slot alignment (>85–90% acc).
  - Stage 2 (Depth 2): Epochs 5–8. Cumulative mix (70% Depth 2 + 30% Depth 1). Learns 2-hop composition (>85% acc).
  - Stage 3 (Depth 3): Epochs 9–12. Cumulative mix (70% Depth 3 + 15% Depth 2 + 15% Depth 1). Drives Depth 3 accuracy $\ge 85\%$.
  - Continuous optimizer preservation: Maintain single `Trainer` instance across all 12 epochs, dynamically swapping `self.train_loader`, preserving Adam moments ($m_t, v_t$) and CosineAnnealingLR.
- **Loss Configuration (Approach C Preservation)**:
  - Quadratic target rate penalty ($r_{\text{target}}=0.20, \lambda_{\text{rate}}=1.0$).
  - Bounded binary entropy penalty ($\lambda_{\text{entropy}}=0.05$).
  - Auxiliary workspace probe loss ($\lambda_{\text{probe}}=0.10$).
  - Guarantees mean write gate $\bar{g} \in [0.10, 0.40]$.

## 2. Worker Ownership & Write Boundaries
- Owned files: `scripts/train_benchmark.py`, `src/data/prontoqa_adapter.py` (if modifying adapter directly), `results/iteration_4/`.
- STRICTLY PROHIBITED: Do NOT modify files owned by previous milestones (`src/models/encoder.py`, `src/models/readout.py`, `src/models/latent_workspace.py`, `src/training/losses.py`, `results/iteration_1/`, `results/iteration_2/`, `results/iteration_3/`).

## 3. Required Deliverables in `results/iteration_4/`
1. `diagnostic_before.json` (baseline depth 3 accuracy: 52.48%, `target_passed: false`)
2. `diagnostic_after.json` (depth 3 accuracy $\ge 85.0\%$, `target_passed: true`, confusion matrix, balanced accuracy)
3. `eval_benchmarks.json` (comprehensive accuracy breakdown across depths 1, 2, 3)
4. `best.pt` (checkpoint with highest validation accuracy, loadable with `strict=True`)
5. `last.pt` (checkpoint at final epoch)
6. `config.yaml` (full YAML configuration)
7. `vocab.pt` (unified vocabulary covering all stages)
8. `metrics.json` and `metrics.csv` (epoch-by-epoch loss and accuracy metrics)
9. `train.log` (complete training logs)
10. `iteration_report.md` (formal iteration report with before vs after comparison and verification commands)
