# Official ProsQA Track — Stage Index

Goal: a fair, reproducible comparison with Coconut on the **official ProsQA test set** (500 examples, hops 3–6, unfiltered).

Rules for this track:
- No DAG/BFS filtering of inputs. Leakage probes must pass before results are reported.
- Model selection on `prosqa_valid.json` only; test evaluated once per final run.
- Every stage has a `SUMMARY.md`: purpose, what was built, verification, results, limitations, next stage.

| Stage | Folder | Status | Headline |
|---|---|---|---|
| 0 — Leakage audit | [stage0_leakage_audit](stage0_leakage_audit/SUMMARY.md) | Complete | DAG-filtered loader leaks the answer (trivial rule = 100%); 16 slots < 28 nodes |
| 1 — Leak-free data + eval harness | [stage1_data_eval](stage1_data_eval/SUMMARY.md) | Complete | Leak removed (legacy probe = 0.500); BFS oracle 100% on forward facts; ProsQA has an in-degree shortcut (~0.67) → report tied subset; use `bidirectional=False` |
| 2 — Training pipeline (N=32, T=8) | [stage2_training](stage2_training/SUMMARY.md) | Complete (smoke only) | Fixed message direction; smoke run 99.0% valid (2k samples, 2 epochs) vs 52% with original direction; ablations: no edges 50.0%, rewired 50.7%, swapped options 0.7% |
| 3 — Full runs + test | [stage3_full_runs](stage3_full_runs/SUMMARY.md) | Complete (3 seeds) | **Test 100% ± 0 over 3 seeds** (500/500 each) at every hop count 3–6; 70k params; ablations clean on all seeds. Input is parsed graph (Coconut reads raw text) |
| 4 — Harder evaluation | [stage4_harder](stage4_harder/SUMMARY.md) | 4a–4d complete (3 seeds) | Graph size generalises (≥0.99 at 128 nodes with slots grown at inference). Sum aggregation fails on proof length past 7 hops. **4c/4d, max-aggregation message passing, 3 seeds:** official test **500/500 on every seed**; trained on ≤6 hops, answers 7–16-hop questions at ≥0.91 on every seed at T = 3H (0.914–0.997 mean), 24 hops 0.79–0.89. At T = 2H only seed 0 holds past 12 hops (per-step propagation rate varies by seed) |
