# Official ProsQA Track — Stage Index

Goal: a fair, reproducible comparison with Coconut on the **official ProsQA test set** (500 examples, hops 3–6, unfiltered).

> **Read the [Stages 0–4 review](review_stage0-4/SUMMARY.md) first (2026-11-14).** With the graph given as parsed facts, ProsQA reduces to reachability (BFS = 1.000), so 500/500 is **not** a like-for-like match with Coconut. The plan is now: learned baselines (Stage 5), then learning the graph from text (Stage 6), then a task beyond reachability (Stage 7).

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
| 4 — Harder evaluation | [stage4_harder](stage4_harder/SUMMARY.md) | 4a–4e complete (3 seeds) | Sum aggregation generalises in graph size but not proof length. 4c/4d max aggregation (answer-only training): test 500/500 × 3 seeds; 7–16 hops ≥0.91 at T = 3H, step rate varies by seed. **4e, max aggregation + per-step reachability probe (labels from the input graph): test 500/500 × 3 seeds; 1.000 on every harder cell with T ≥ hops (to 48 hops, 128 nodes), chance when T < hops, no drift at T = 128.** Trained on ≤6-hop ProsQA only |
| Review — Stages 0–4 | [review_stage0-4](review_stage0-4/SUMMARY.md) | Complete | 500/500 shows the inductive bias fits given-graph reachability, not reasoning comparable to Coconut. The architecture encodes most of BFS; 4c–4e rediscover known results (algorithmic alignment, max aggregation, stepwise supervision). Plan revised |
| 5 — Learned baselines | [stage5_baselines](stage5_baselines/SUMMARY.md) ([proposal](stage5_baselines/PROPOSAL.md)) | Complete (Phase A seed 0 × 8 models; Phase B 3 seeds × B4/B5/B7 + test) | **LIMINAL ≈ a size-matched aligned GNN.** GIN-max, 1 tied layer: test 500/500 × 3 seeds with and without the probe. Without the probe it extrapolates better than LIMINAL 4d (≥0.99 at T = 2H/3H to 24 hops on every seed, against 0.52 ± 0.29 at 2H). With the probe it equals 4e for T ≥ 2H; at T = H it is exact on 2/3 seeds (4e: 3/3), not significant. Edge-free transformer: shortcut only (test 0.67, tied 0.52–0.54). Pre-registered "LIMINAL adds something" criterion **not met** |
| 6 — Learn the graph | — | Planned | No given edges or entity bijection; paraphrased/noisy text; replaces the old "text encoder" Stage 5 |
| 7 — Beyond reachability | — | Planned | CLUTRR, ProofWriter/ProntoQA or MetaQA |
