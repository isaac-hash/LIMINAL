All checks pass. Here's the summary.

## What I did

I re-ran the Phase 8 diagnostics against the checkpoints actually on disk, then built the missing layer of the investigation.

### Three Phase 8 claims do not reproduce

| Claim | Reality on disk |
|---|---|
| All conditions = 51.8% | **48.0%** (240/500), all three |
| All predict Class 0 | All predict **Class 1** |
| Root cause = per-fact wash-out in 8 slots → increase capacity | Root cause = **the output does not depend on the input** |

The decisive number isn't accuracy: `std(margin) across examples = 7.6e-8` while `mean |margin| = 1.4e-2`. Across 500 completely different graphs the logits move by less than one part in 10⁵. That is a constant, not a majority-class predictor.

Two artifacts explain the discrepancy: `metrics.csv` is *appended* (two runs concatenated in one file — now fixed), and `eval_prosqa_A/*.json` came from a checkpoint state that no longer exists. Corrected data volume too: **255** facts/example, not 382.

### The data is provably fine
A BFS reachability oracle over *the same fact tuples the model receives* solves **500/500 = 100%**, with 0 ambiguous cases and 100% relation-fact coverage. So the failure is unambiguously architectural.

### Why C/D/E cannot work
- **C** (more capacity): signal grows 1.68e-4 → 5.07e-4 — 3× on a quantity already 437× too small. Averaging is capacity-independent.
- **D** (T=8): Test 3 already showed 48.0% for T ∈ {2,4,6,8,12}. Propagating a constant yields a constant.
- **E** (warm-up): gate collapse is a symptom. Condition B is the counterfactual — gate forced open, 0/500 flips.

### Controlled attribution (500 examples, 1,260 steps, one factor at a time)

| Run | N | d | routing | E₀ | readout | train acc |
|---|---|--:|---|---|---|--:|
| Baseline | 8 | 32 | positional | no | invariant | **0.520** (dead) |
| V1 structure only | 8 | 32 | entity | yes | flatten | 0.694 |
| V2 all-but-readout | 32 | 64 | entity | yes | invariant | **0.520** (dead) |
| V3 structure+capacity | 32 | 64 | entity | yes | flatten | **0.812** |

**V2 is the key row**: more slots, more dims, identity routing, real adjacency, and the full L1 warm-up — every remedy the report proposed — leaves the model *identical to the baseline*. Swapping only the readout revives it. Fixing only structure at the original 8/32 also revives it (0.520 → 0.694).

### Code
- `Encoder`: selectable `encoder_routing` (positional/entity/key), vectorised scatter pooling (bit-identical for `positional`), slot-occupancy mask → passed as `A_0`.
- `relation_edges`: builds `E_0` from the input's relation facts (the DAG never reached message passing before — it ran on a learned `edge_prior`).
- `readout_mode`: `flatten` preserves slot identity (pairwise slot cosine: 0.635 → 0.986 through 4 message-passing steps, which is why a mean readout cannot work).
- **Bug fix**: `Trainer` ignored `gumbel_tau_*` and `write_sparsity_warmup_epochs` — these existed in config and were honoured only by `SequentialTrainer`. That is the actual cause of Condition E's `ḡ → 1.4e-04`, not a "sparsity trap".
- New `scripts/diagnose_signal_propagation.py` + 15 tests. **156 passed, 10 skipped.**

All new fields default to the previous behaviour, so existing checkpoints load and run unchanged.

### Limitations
V1–V3 fit only 500 examples — they measure *learnability*, not skill; test accuracy is ~47–48% for all of them. `flatten` is a blunt instrument (it removes permutation invariance rather than installing the right invariance), and message aggregation still sums over all senders regardless of edges. Full write-up in `phase_9_signal_propagation_report.md`.

**Next experiment:** reduce the readout to a query-conditioned one (read the two slots named by `query_opt0`/`query_opt1`), then make message passing edge-gated — capacity and depth only become meaningful variables after those two.