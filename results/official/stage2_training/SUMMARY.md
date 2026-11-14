# Stage 2 — Training Pipeline (32 slots, 8 reasoning steps, internal graph only)

**Date:** 2026-11-13
**Status:** Pipeline built and smoke-tested on valid. **Full training run not yet done; test split not yet scored.**
**Built by:** Stage 2 subagent. Reviewed, re-tested and ablation-checked by the main session.

## Purpose

Train LIMINAL's internal latent graph on the leak-free official ProsQA data from Stage 1:
- 32 slots, one per entity
- 8 message-passing steps, enough for the 6-hop questions
- external workspace switched off
- model selection on valid only

## What was built

| File | Contents |
|---|---|
| `configs/experiments/official_n32.yaml` | Model and training config. Every choice is commented |
| `scripts/train_official.py` | Training and evaluation entry point |
| `src/utils/slot_guard.py` | `assert_slot_bijection`, `assert_no_slot_collisions`, `assert_query_slots(model, batch, records, vocab)` |
| `tests/test_train_official.py` | 18 tests on synthetic graphs |

## Config choices

- `latent_slots: 32`. The largest graph has 28 nodes.
- `latent_dim: 64`.
- `reasoning_steps: 8`. The longest proof has 6 hops, so this leaves 2 steps of slack.
- `encoder_routing: entity`, `relation_edges: true`, `edge_gating: true`, `query_readout: true`.
- External workspace, activity and resolution modules disabled. The loss reduces to plain cross-entropy.
- `bidirectional: false`. With reverse facts the model can't tell edge direction (Stage 1, Limitation 1).
- **`relation_direction: reversed`.** This was found during this stage.
  - In `ReasoningModel`, messages travel from an edge's destination to its source. A gradient check on a chain confirms it: root → target influence is 0, target → root is non-zero.
  - With forward-only "X is a Y" facts, the root therefore never sends information toward the options.
  - The script swaps subject and object of every relation fact after loading, so messages flow from the root down to its descendants.
  - The setting is saved in each run's `config_resolved.yaml`. Any outside evaluation must apply the same swap (`reverse_relation_facts`).
- AdamW, LR warmup then cosine decay, gradient clipping, early stopping on valid accuracy (patience 8).

## Guardrails

- **Slot guards run before training; any failure aborts the run.** They check:
  - the vocabulary maps one-to-one onto slots
  - no two entities in an example share a slot
  - every relation destination exists in `vocab.keys` and every query option in `vocab.ops` (a missing token silently drops the edge or sends the option to slot 0)
  - `model._query_slots` resolves the expected root and option slots
- **Test access.** `require_test_access` / `TestSplitAccessError` block test evaluation unless `--final-test` is passed. The test split is otherwise loaded only for structural guards: labels aren't read and no forward pass runs.
- **Run hygiene.**
  - Training aborts on NaN/inf loss (`NonFiniteLossError`).
  - Python, NumPy and torch are all seeded, and the DataLoader uses a seeded generator.
  - Each run writes to its own timestamped folder (created with `exist_ok=False`) containing `best.pt`, `vocab.pt`/`vocab.json`, `config_resolved.yaml`, `run_meta.json` (git commit, CLI args, environment), a per-epoch `epochs.jsonl`, `summary.json` and the valid predictions.
- **Reported each epoch:** valid accuracy per hop, on the **in-degree-tied subset**, and the in-degree shortcut baseline.

## Verification

### Tests
- Full suite before the change: 242 passed, 10 skipped.
- After the change: **282 passed, 10 skipped, 0 failed**. The main session re-ran this: 282 passed in 79 s.
- The 18 new tests cover:
  - overfitting one batch
  - identical losses for identical seeds
  - slot guards catching a deliberately colliding vocabulary
  - a checkpoint round trip giving identical logits
  - `reasoning_steps` changing the computation
  - the test-access guard

### Smoke runs
Setup: 2,000 training samples, 2 epochs, full valid split (n = 300), seed 0.

| Edge direction | Valid acc (95% CI) | Hop 3 / 4 / 5 / 6 | In-degree-tied subset (n = 98) |
|---|---|---|---|
| **reversed** (root → descendants) | **0.990** (0.977–1.000) | 0.984 / 1.000 / 0.972 / 1.000 | 0.990 |
| forward (as written in the data) | 0.520 (chance) | — | 0.459 |

For reference, the in-degree shortcut scores 0.667 overall and 0.748 on non-tied examples. The reversed model scores 0.990 on the tied subset, where that shortcut gives nothing. The forward-direction run uses identical data and code except for edge direction, and stays at chance. That rules out a data leak as the source of the 0.99.

**Learning curve (reversed run):**

| Epoch | Train acc | Valid acc |
|---|---|---|
| 0 | 0.63 | 0.73 |
| 1 | 0.93 | 0.99 |

### Main-session ablations on the smoke checkpoint
See the section *Ablation controls* below. It is filled in once those checks finish.

## Timing
- Full training split: 0.48–0.56 s/step at batch 32, 559 steps per epoch, so about **4.5–5.2 minutes per epoch** on the Ryzen 3 CPU.
- 40 epochs would take about 3–3.5 hours. Early stopping may end it sooner.

## Limitations

1. One seed, 2 epochs, 2,000 training samples, valid only. **Nothing is measured on test yet.**
2. The valid split is small (n = 300, only 7 six-hop examples).
3. The edge-direction fix lives in the data layer (`reverse_relation_facts`), not the model. A cleaner fix later is a direction flag in `model.py::_build_relation_edges`. Not done, to keep `model.py` stable.
4. Determinism across machines and thread counts is untested.
5. **Comparing with Coconut:** LIMINAL receives the parsed graph (edges as structured facts), while Coconut reads raw text. Any comparison must state this.
6. The subagent couldn't write this file itself. The main session wrote it from the subagent's report and its own checks.

## Next stage

Stage 3, full runs on the complete training split with validation-based early stopping, scoring test once per run:

```
python scripts/train_official.py --seed 0 --final-test
```

Then repeat with at least 3 seeds and report mean ± std, per-hop accuracy and in-degree-tied accuracy on test.

## Ablation controls (main session, smoke checkpoint, valid n = 300)

Script: `verify_smoke.py`, kept in the main session's scratch folder and run against `smoke2k_rev_20261113T154338Z/best.pt`.

| Condition | Expected if the model follows paths | Observed |
|---|---|---|
| Normal input | — | **0.990** |
| All relation facts deleted | about 0.5 | **0.500** |
| Each edge's destination randomly rewired within the example | about 0.5 | **0.507** |
| The two query options swapped | about 1 − normal | **0.007** |

The prediction depends entirely on the graph's edges. With no edges, or with edges that no longer form the real paths, the model is at chance. When the options are swapped, it flips its answer almost every time. That is the behaviour expected of a model that answers by following root → option paths, and not of one using a positional or label shortcut.
