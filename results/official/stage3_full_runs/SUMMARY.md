# Stage 3 — Full Training Runs and Official Test Evaluation (seeds 0, 1, 2)

**Date:** 2026-11-13
**Status:** Complete: 3 seeds, test scored once per run.
**Run directories:** `full_seed0_20261113T161658Z/`, `full_seed1_20261113T175604Z/`, `full_seed2_20261113T183407Z/`
**Command:** `python scripts/train_official.py --seed <s> --final-test --run-name full_seed<s> --out-root results/official/stage3_full_runs`

## Purpose

Train the Stage 2 configuration on the complete official ProsQA training split. Select the checkpoint on valid only, then score the official 500-example test split **once**.

## Setup

| Item | Value |
|---|---|
| Data | Official ProsQA: train 17,886 / valid 300 / test 500. Unfiltered; local entity names; forward-only facts with direction reversed for message passing (Stage 2) |
| Model | `ReasoningModel` internal latent graph only, external workspace off. 32 slots, latent_dim 64, 8 reasoning steps, **70,484 parameters** |
| Optimiser | AdamW, lr 1e-3, warmup 1 epoch then cosine, gradient clipping, batch 32, 559 steps/epoch |
| Selection | Best valid accuracy; early stopping with patience 8 |
| Hardware | CPU (AMD Ryzen 3 3250U), about 250 s/epoch |
| Guards (all passed) | vocab–slot bijection (32/32); no slot collisions; query slots checked on 17,886 + 300 + 500 records |

## Training curve

| Epoch | Train loss | Train acc | Valid acc | In-degree-tied valid acc (n = 98) |
|---|---|---|---|---|
| 0 | 0.2079 | 0.885 | **1.000** | 1.000 |
| 1 | 0.0001 | 1.000 | 1.000 | 1.000 |
| 2–8 | 0.0000 | 1.000 | 1.000 | 1.000 |

The best checkpoint is from epoch 0, the first epoch to reach 1.000 on valid. Early stopping triggered after epoch 8. Total wall time was about 38 minutes.

## Official test result (scored once)

| Subset | n | Accuracy | 95% bootstrap CI |
|---|---|---|---|
| **All** | 500 | **1.000** (500/500) | [1.000, 1.000] |
| 3 hops | 202 | 1.000 | [1.000, 1.000] |
| 4 hops | 217 | 1.000 | [1.000, 1.000] |
| 5 hops | 69 | 1.000 | [1.000, 1.000] |
| 6 hops | 12 | 1.000 | [1.000, 1.000] |
| In-degree-tied subset* | 160 | 1.000 | — |

*Implied by 500/500. On this subset the in-degree shortcut gives nothing.

The bootstrap CI collapses to a single point when every prediction is correct. A more useful bound is the exact binomial (Clopper–Pearson) 95% lower bound for 500/500, which is **0.9926**.

## Ablation controls (valid split, final checkpoint)

Script: `scripts/verify_ablations.py stage3_full_runs/full_seed0_20261113T161658Z`

| Condition | Expected if the model follows paths | Observed |
|---|---|---|
| Normal | — | 1.000 |
| All relation facts deleted | about 0.5 | 0.500 |
| Edge destinations randomly rewired | about 0.5 | 0.437 |
| The two options swapped | about 0.0 | 0.000 |

Predictions depend entirely on the graph's edges. With the edges removed or scrambled the model is at chance or slightly below, and swapping the options flips every answer.

## Three-seed result (Stage 3b)

Seeds 1 and 2 were run with the identical command and config. Each run scored test exactly once.

| Seed | Best epoch | Stopped at | Valid | **Test (n = 500)** | Hop 3 / 4 / 5 / 6 |
|---|---|---|---|---|---|
| 0 | 0 | 8 | 1.000 | **1.000** | 1.000 / 1.000 / 1.000 / 1.000 |
| 1 | 0 | 8 | 1.000 | **1.000** | 1.000 / 1.000 / 1.000 / 1.000 |
| 2 | 0 | 8 | 1.000 | **1.000** | 1.000 / 1.000 / 1.000 / 1.000 |
| **Mean ± std** | | | 1.000 ± 0.000 | **1.000 ± 0.000** | |

The in-degree-tied test subset (n = 160) is 1.000 for every seed, implied by 500/500.

Per-run exact binomial 95% lower bound: **0.9926**. The three runs share the same 500 test items, so they are not pooled into a tighter bound. Seed variance is zero, but that only tells us training is stable, not that the true error rate is below 0.74%.

### Ablations, all seeds (valid, n = 300)

| Condition | Seed 0 | Seed 1 | Seed 2 | Expected |
|---|---|---|---|---|
| Normal | 1.000 | 1.000 | 1.000 | — |
| All relation facts deleted | 0.500 | 0.500 | 0.500 | about 0.5 |
| Edge destinations randomly rewired | 0.437 | 0.430 | 0.497 | about 0.5 |
| The two options swapped | 0.000 | 0.000 | 0.000 | about 0.0 |

All three checkpoints behave identically on the controls. Each answers from the graph's edges and has no positional or label shortcut.

## Comparison with Coconut

| Method | Input | Test acc |
|---|---|---|
| GPT-2, no chain of thought (Coconut paper) | raw text | about 77% |
| Coconut (Hao et al., 2024) | raw text | about 97% |
| **LIMINAL internal graph (3 seeds)** | **parsed graph facts** | **100% ± 0 (500/500 each)** |

Coconut figures are as reported in the Coconut paper and have not been reproduced here.

**This is not yet a head-to-head comparison.** LIMINAL receives the "Every X is a Y" statements already parsed into structured facts with local entity names. Coconut has to read raw English. With structured input, ProsQA reduces to graph reachability: a breadth-first search over the same facts also scores 100% (Stage 1). What this run shows:
- A 70k-parameter latent graph model learns to carry out multi-hop reachability exactly, in a single training epoch.
- It does this without generating tokens, and without the answer-leaking filter used before (Stage 0).

What it doesn't show: that LIMINAL reasons better than Coconut from the same text input.

*Update 2026-11-14:* the [Stages 0–4 review](../review_stage0-4/SUMMARY.md) concludes that the input format is the main difference between the two tasks, not a side caveat.

## Limitations

1. ~~One seed~~ Resolved in 3b: three seeds, all 500/500.
2. ProsQA is now saturated for this model. It can't tell apart improvements at the top end.
3. Input asymmetry with Coconut, as above.
4. Test hops stop at 6, and graphs at 28 nodes with 32 slots. Generalisation to longer proofs and larger graphs (more nodes than slots) is untested.
5. The edge-direction fix is in the data layer, not the model.

## Next stage (proposed)

- ~~**3b:** seeds 1 and 2~~ Done (see above).
- **4, harder evaluation where the model isn't saturated:**
  - longer proofs than in training (train on 3–4 hops, test on 5–6 and on synthetic 8–12-hop graphs)
  - graphs with more nodes than slots
- **5, closing the input gap:** a small learned text encoder that reads the raw ProsQA sentences (no regex parser) and feeds the latent graph. This is the setting where a claim to beat Coconut would be fair.
