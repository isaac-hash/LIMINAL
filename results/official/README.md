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
| 4 — Harder evaluation | [stage4_harder](stage4_harder/SUMMARY.md) | 4a–4c complete (4c: seed 0 only) | Graph size generalises (0.98 at 128 nodes with slots grown at inference). **Proof length does not:** chance from 8 hops; more steps *hurt* (7 hops: 0.81 → 0.16). Random-depth training fixes that near range (7 hops → 0.88) but not beyond 8. **4c, max-aggregation message passing:** trained on ≤6 hops, answers 7–16-hop questions at 96–100% and 24 hops at 86–89% (T = 2H); T = #nodes (hop-agnostic) 0.87–1.00. Seeds 1–2 and official test pending |
