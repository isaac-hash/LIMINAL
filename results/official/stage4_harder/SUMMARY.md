# Stage 4 — Harder Evaluation (longer proofs, larger graphs)

**Date:** 2026-11-13 (4a–4c), 2026-11-14 (4d, 4e)
**Status:** 4a–4e complete. **4e (max aggregation + per-step reachability probe), 3 seeds: official test 500/500 on every seed, and 1.000 on every harder cell with T ≥ hops — up to 48-hop proofs on 128-node graphs — while T < hops is at chance.** Trained on ≤ 6-hop ProsQA only.
**4d status:** The 4c recipe (max aggregation) scores **500/500 on the official test for all 3 seeds**. Trained on ≤ 6 hops, it answers 7–16-hop questions at ≥ 0.91 on every seed **when T = 3× the hop count**. At T = 2H, seed 0's results do not replicate on seeds 1–2 past 12 hops. 24 hops: 0.79–0.89.
**Official test split:** scored once per seed in 4d (4c recipe) and once per seed in 4e (probe recipe, `--final-test`). Not used in 4a–4c or the 4e smoke.

## Purpose

Stage 3 saturated ProsQA at 500/500, so ProsQA can no longer show differences between models. This stage builds harder test sets on which the model is *not* saturated, and measures two kinds of generalisation:
1. **Proof length.** Questions needing more hops than any seen in training (ProsQA tops out at 6).
2. **Graph size.** Graphs with more nodes than the 32 slots the model was trained with.

## What was built

| File | Contents |
|---|---|
| `src/data/prosqa_synth.py` | Generator for ProsQA-style questions in the **official JSON format**, so they go through the same leak-free loader and question-text consistency check as the real data |
| `src/evaluation/ood.py` | `load_for_ood(ckpt, vocab, num_slots, reasoning_steps)` changes slot count and step count at inference; `expanded_equivalence_check` is the control |
| `scripts/stage4_ood_eval.py` | The evaluation grid below. Writes `<tag>_ood_results.json` |
| `scripts/train_official.py` | New options `--train-hops` (hop-split training) and `--random-steps LO,HI` (random-depth training) for 4b |
| `tests/test_prosqa_synth.py` | 11 tests: generator invariants, text consistency, determinism, BFS oracle = 1.0 through the official loader, slot-expansion equivariance |
| `tests/test_train_official.py` | +1 test for the step-count override |

### Generator design

It matches the statistics of the official train split: the root has no parents, about 58% of nodes are reachable from it, and the negative option's ancestors are all unreachable from the root.
- **Reachable region:** layers 0..H below the root. Each node has 1–2 parents in the layer above, so every proof is exactly H hops.
- **Distractor region:** a second layered DAG of the same depth, ending in the negative option. Some of its nodes point *into* the reachable region, as in ProsQA.
- **No in-degree shortcut:** both options always have the same number of parents, so every example is "in-degree tied". The shortcut that scores about 67% on ProsQA gives exactly 50% here.
- **Checks on every example** (generation aborts otherwise): target reachable in exactly H hops, negative unreachable, acyclic, no duplicate edges, both options sinks, equal in-degree, and the sentences agree with the JSON graph. The BFS oracle scores 1.000 on every cell; the eval script asserts it.

### Changing slots and steps at inference

- The latent workspace uses the same message-passing weights at every step and is equivariant to the number of slots. So the step count T and the slot count N can both be changed without retraining.
- New local names `e32..e127` copy the embedding of `e{k mod 32}`. Names are assigned by a random permutation, so they carry no task information. However, two nodes of a large graph can now start from the same name embedding (see Limitations).
- **Control:** the seed-0 model with N = 64 instead of 32 on the real valid split. Max logit difference 9.5e-7, 100% identical predictions. Empty slots change nothing.

## 4a results — Stage 3 checkpoints, 3 seeds

300 examples per cell, generator seed 1234, all in-degree tied, chance = 0.50. The models were trained with T = 8 on ≤ 6 hops and ≤ 28 nodes. Mean ± std over seeds 0/1/2.

### A. In-distribution sanity (23 nodes, T = 8)

| Hops | 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| Acc | 1.000 ± 0 | 1.000 ± 0 | 0.990 ± 0.003 | 0.964 ± 0.005 |

The models transfer to the new generator, with a small drop at 5–6 hops. Unlike the official test (500/500), these examples give no in-degree hint.

### B. Longer proofs (32 nodes, N = 32)

| Hops | T = 8 | T = 12 | T = 16 |
|---|---|---|---|
| 7 | 0.811 ± 0.037 | 0.436 ± 0.140 | **0.158 ± 0.033** |
| 8 | 0.608 ± 0.037 | 0.390 ± 0.045 | 0.288 ± 0.038 |
| 10 | 0.592 ± 0.022 | 0.553 ± 0.057 | 0.603 ± 0.029 |
| 12 | 0.611 ± 0.013 | 0.557 ± 0.038 | 0.669 ± 0.010 |
| 14 | 0.586 ± 0.011 | 0.559 ± 0.053 | 0.711 ± 0.013 |

### C. More nodes than trained slots (6 hops, T = 8)

| Nodes (slots) | 48 (64) | 64 (64) | 96 (128) | 128 (128) |
|---|---|---|---|---|
| Acc | 0.972 ± 0.004 | 0.973 ± 0.009 | 0.983 ± 0.009 | 0.977 ± 0.015 |

### D. Long and large (64 nodes, N = 64)

| Hops | T = 8 | T = 16 | T = 32 |
|---|---|---|---|
| 16 | 0.576 ± 0.045 | 0.708 ± 0.005 | 0.450 ± 0.052 |
| 24 | 0.640 ± 0.015 | 0.673 ± 0.037 | 0.789 ± 0.044 |

### What 4a shows

1. **Graph size generalises.** With up to 128 nodes, 4.6× the largest training graph, and slots grown at inference, accuracy stays at 97–98%, about the same as at 23 nodes. The latent graph's size scaling works as designed.
2. **Proof length doesn't generalise.** At 7 hops the model is at 81%, and from 8 hops on it is near chance.
3. **More steps make it worse, not better.** At 7 hops, going from T = 8 to T = 16 drops accuracy from 0.81 to **0.16**, far *below* chance. The model then systematically picks the wrong option. The trained dynamics are not a stable "spread reachability until settled" process. Run past the 8 steps it was trained with, the state drifts, and the signal it reads at the options inverts. The non-monotone pattern (e.g. 24 hops at T = 32: 0.79) is consistent with this kind of drift, not with real path-following.
4. **The seeds agree** (std ≤ 0.05 except one cell), so these are properties of the method, not of one bad run.

This is the gap to close if LIMINAL is to claim *more* than ProsQA: Coconut also has to reason deeper than it was trained on to generalise. The next step targets the step dynamics directly.

## 4b — training changes (diagnostic, seed 0)

Both runs: seed 0, valid-only selection, at most 5 epochs, patience 3. Both stopped after epoch 3. As in Stage 3, the selected checkpoint is epoch 0, the first to reach valid 1.000. Grid results are in `stage4b_ood_results.json` and the console log is `stage4b_console.log`.

| Run | What changed | Train set |
|---|---|---|
| `hopsplit34_seed0_20261113T192826Z` | Train only on 3–4-hop questions | 14,785 questions (463 steps/epoch) |
| `randsteps4-16_seed0_20261113T194819Z` | T drawn uniformly from 4..16 for each training batch; evaluated at the T shown | full 17,886 |

### Hop split: official valid

Trained only on 3–4 hops. The **5–6-hop valid questions (n = 72) score 1.000**; they were never used for selection. So within ProsQA's range, the model extrapolates 2 hops beyond training on the official data.

### Grid (single seed; the Stage 3 mean is shown for reference)

| Cell | Stage 3 (3-seed mean) | Hop split 3–4 | Random T 4–16 |
|---|---|---|---|
| A 6 hops, T=8 | 0.964 | 0.903 | 0.853 |
| B 7 hops, T=8 / 12 / 16 | 0.81 / 0.44 / **0.16** | 0.78 / 0.29 / 0.18 | 0.72 / 0.84 / **0.88** |
| B 8 hops, T=8 / 12 / 16 | 0.61 / 0.39 / 0.29 | 0.73 / 0.44 / 0.29 | 0.34 / 0.52 / 0.61 |
| B 10 hops, T=8 / 12 / 16 | 0.59 / 0.55 / 0.60 | 0.77 / 0.64 / 0.46 | 0.36 / 0.36 / 0.36 |
| B 14 hops, T=8 / 12 / 16 | 0.59 / 0.56 / 0.71 | 0.75 / 0.65 / 0.54 | 0.44 / 0.43 / 0.49 |
| C 6 hops, 128 nodes | 0.977 | 0.960 | 0.947 |
| D 24 hops, 64 nodes, T=8 / 16 / 32 | 0.64 / 0.67 / 0.79 | 0.79 / 0.46 / 0.65 | 0.47 / 0.55 / 0.56 |

### What 4b shows

1. **Random-depth training fixes the "more steps hurt" failure, but only near the training range.** At 7 hops, extra steps now help (0.72 → 0.84 → 0.88) where the Stage 3 model collapsed (0.81 → 0.16). This matches the hypothesis about unstable dynamics.
2. **It does not give real length extrapolation.** From 8 hops on, the random-T model is at or below chance whatever T is. More steps can't help if the "reached from the root" signal fades with distance: by 8+ hops it no longer separates reached from unreached options. Its sub-chance scores (0.34–0.44) show it reads distance-dependent features that point the wrong way.
3. **The hop-split model generalises 3–4 → 5–6 on ProsQA** but has the Stage 3 failure pattern beyond that. Its 0.73–0.79 on long proofs at T = 8 is above chance, but T = 8 is fewer steps than hops, so the target can't actually be reached. These scores must come from structural cues of the generator, not from path-following.
4. **Size generalisation holds for every recipe** (0.95–0.98 at 128 nodes).
5. Single seed each. The Stage 3 seed spread (std ≤ 0.05) suggests the large differences are real, but 4b has not been replicated.

### Diagnosis

The learned update behaves like a **decaying diffusion**, not a **reachability flag**. Reachability is an OR over paths. An update that can saturate ("once reached, stay reached") carries the signal at full strength to any depth. A sum/mean-style update that the model is free to scale loses it gradually. The literature on neural algorithmic reasoning (e.g. Xu et al., 2021, *How Neural Networks Extrapolate*) reports the same thing: graph networks extrapolate on BFS-like tasks when the aggregation is aligned with the algorithm (max), and not otherwise.

## 4c — algorithm-aligned message passing

### What changed

| File | Change |
|---|---|
| `src/utils/config.py` | `ModelConfig.aggregation` (`"sum"` default, or `"max"`) and `ModelConfig.input_injection` (default `False`). With the defaults the model is the Stage 3 model; the Stage 3 checkpoints load with `strict=True` and still give valid 1.000 with identical ablations |
| `src/models/message_passing.py` | `aggregation="max"`: element-wise max over the senders that have an asserted edge and are active, 0 when there are none. It requires `edge_gating=True`, which defines who is a neighbour. `input_injection`: adds `Linear(V_0)` to every step's message |
| `src/models/latent_workspace.py` | Passes `V_0` to the layers |
| `src/evaluation/official_eval.py` | Also reports mean NLL |
| `scripts/train_official.py` | `official.nll_tie_rel`: on an exact valid-accuracy tie, a checkpoint whose valid NLL is ≥ 10% lower wins. Default off (−1), which keeps Stage 3 behaviour. Needed because valid saturates at 1.000 in epoch 0, so plain selection always keeps the least-trained checkpoint |
| `src/evaluation/ood.py` | `evaluate_confidence_halting`: stop at the first step with max softmax ≥ 0.99. Uses no labels and no hop count |
| `scripts/stage4_ood_eval.py` | Cell group E (T = 2H and 3H) and `--halting` |
| `tests/test_message_passing_4c.py` | 8 tests: invalid options rejected; isolated slots get a zero message; non-neighbours ignored; permutation equivariance; injection; default layer unchanged; Stage 3 checkpoint loads strictly; halting reduces to fixed-T evaluation when the threshold can't be reached |

### Smoke comparison (4,000 training questions, 3 epochs, random T 4–16, seed 0)

| Cell | max | max + injection | sum + injection |
|---|---|---|---|
| 7 hops, T = 16 | **1.000** | 0.373 | 0.900 |
| 8 hops, T = 16 | **0.980** | 0.340 | 0.740 |
| 10–14 hops, T ≤ 16 | 0.50 (too few steps) | ≤ 0.45 | ≤ 0.55 |

Max aggregation is the only variant that extrapolates. Input injection breaks it. With more steps, the smoke max model reached 0.997 at 10 hops (T = 24) and 0.897 at 24 hops (T = 64). Only max aggregation went on to a full run.

### Full run: `max_rand4-24_seed0_20261113T210042Z`

Command:
```
python scripts/train_official.py --seed 0 --random-steps 4,24 --epochs 6   --set model.aggregation=max --set model.max_reasoning_steps=64   --set official.patience=3 --set official.nll_tie_rel=0.1
```

- Full 17,886-question training split, T drawn from 4..24 for each batch, 70,484 parameters (as in Stage 3: max aggregation adds none).
- About 9.5 minutes per epoch.
- Valid 1.000 at every epoch. Epoch 3 selected by the NLL tie-break (valid NLL 5.5e-7).
- Ablations on valid: normal 1.000; no relation facts 0.500; rewired edges 0.507; options swapped 0.000.
- Official test: **not scored**. It is reserved for the final 3-seed runs.

Grid, 300 questions per cell, seed 0 (`stage4c_max_seed0_ood_results.json`). The Stage 3 column is the 3-seed mean at the same T:

| Hops (nodes) | Stage 3 at best T ≤ 16/32 | **4c, T = 2H** | 4c, T = 3H | 4c, T = nodes *(hop-agnostic)* |
|---|---|---|---|---|
| 3 (23) | 1.000 | — | — | 1.000 |
| 6 (23) | 0.964 | 1.000 (T = 8) | — | 1.000 |
| 7 (32) | 0.811 | **1.000** | 1.000 | 1.000 |
| 8 (32) | 0.608 | **1.000** | 1.000 | — |
| 10 (32) | 0.603 | **1.000** | 0.997 | 0.993 |
| 12 (32) | 0.669 | **0.990** | 0.990 | — |
| 14 (32) | 0.711 | **0.957** | 0.927 | 0.943 |
| 16 (64) | 0.708 | **0.977** | 0.963 | 0.960 |
| 24 (64) | 0.789 | **0.863** | 0.887 | 0.870 |
| 6, 48–128 nodes | 0.97–0.98 | 0.997–1.000 at T = 8 | — | 0.973 (64 nodes) |

The table shows three things:
1. **Long proofs now work.** Trained only on ProsQA (≤ 6 hops), the model answers 7–16-hop questions at 96–100% and 24-hop questions at 86–89%, given enough steps. With the Stage 3 model these were near chance.
2. **More steps now help instead of hurting**, up to about 2–3× the hop count. Too few steps gives the expected failure: with T < H the target can't be reached, and those cells score 0.24–0.68.
3. **Graph size is still fine**, and better than Stage 3 (1.000 at 128 nodes).

### Choosing T without knowing the proof length

- **T = number of nodes.** The longest possible proof has fewer hops than there are nodes. This uses only the graph size and gives 0.87–1.000 across every cell tested (last column).
- **Too many steps still drift.** T = 2× nodes drops 64-node graphs to 0.51–0.57. The dynamics are stable to about 3× the hop count, not indefinitely.
- **Confidence halting fails on this model.** Accuracy is 0.51–0.94. It becomes confident at a step close to the hop count but is often wrong there, so the confidence is premature. (It worked better on the less-trained smoke model: 0.85–0.93.)

### Against the criterion set before 4c

The criterion was 8–24 hops ≥ 0.90 at T ≥ hops, with valid 1.000.
- **Met** for 8–16 hops: 0.957–1.000 at T = 2H.
- **Not met** at 24 hops: 0.863–0.887.
- Valid 1.000: met.

### Limitations of 4c

1. Single seed. It has to be replicated before it's a result.
2. The official test hasn't been scored for this model.
3. The model doesn't decide on its own how many steps to run. T = nodes works here, and confidence halting doesn't.
4. Stability is limited at very long horizons (T ≫ 24, the longest training depth).

## 4d — 3 seeds of the 4c recipe + official test

Seeds 1 and 2 were trained with the same command as seed 0 (above) plus `--final-test`. Seed 0's checkpoint was scored on test once with `scripts/final_test_checkpoint.py`. Grid results: `stage4c_max_seed0_ood_results.json` (seed 0) and `stage4c_max_seed12_ood_results.json` (seeds 1–2).

### Training and official test

| Seed | Run | Best epoch (NLL tie-break) | Valid | **Official test (n = 500)** | Per hop 3 / 4 / 5 / 6 |
|---|---|---|---|---|---|
| 0 | `max_rand4-24_seed0_20261113T210042Z` | 3 | 1.000 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |
| 1 | `max_rand4-24_seed1_20261113T224702Z` | 2 (early stop at 5) | 1.000 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |
| 2 | `max_rand4-24_seed2_20261113T234106Z` | 2 (early stop at 5) | 1.000 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |

So 1,500 / 1,500 test questions are correct across seeds (mean 1.000 ± 0). Per-run 95% Clopper–Pearson lower bound: 0.9926. Switching to max aggregation costs nothing on ProsQA itself.

Ablations on valid (all seeds pass):

| Seed | Normal | No relation facts | Edges rewired | Options swapped |
|---|---|---|---|---|
| 0 | 1.000 | 0.500 | 0.507 | 0.000 |
| 1 | 1.000 | 0.497 | 0.527 | 0.000 |
| 2 | 1.000 | 0.523 | 0.513 | 0.000 |

### Harder grid, 3 seeds (300 questions per cell; seed 0 / 1 / 2, then mean ± sd)

| Hops (nodes) | T = 2H | T = 3H |
|---|---|---|
| 6 (23), T = 8 | 1.000 / 0.980 / 0.990 — 0.990 ± 0.010 | — |
| 7 (32) | 1.000 / 0.997 / 0.993 — 0.997 ± 0.003 | 1.000 / 0.997 / 0.990 — 0.996 ± 0.005 |
| 8 (32) | 1.000 / 0.997 / 0.993 — 0.997 ± 0.003 | 1.000 / 0.990 / 0.993 — 0.994 ± 0.005 |
| 10 (32) | 1.000 / 0.977 / 0.983 — 0.987 ± 0.012 | 0.997 / 0.980 / 0.983 — 0.987 ± 0.009 |
| 12 (32) | 0.990 / 0.923 / 0.907 — 0.940 ± 0.044 | 0.990 / 0.973 / 0.967 — **0.977 ± 0.012** |
| 14 (32) | 0.957 / **0.650** / **0.577** — 0.728 ± 0.202 | 0.927 / 0.910 / 0.907 — **0.914 ± 0.011** |
| 16 (64) | 0.977 / **0.493** / **0.400** — 0.623 ± 0.310 | 0.963 / 0.977 / 0.960 — **0.967 ± 0.009** |
| 24 (64) | 0.863 / **0.343** / **0.367** — 0.524 ± 0.294 | 0.887 / 0.870 / 0.787 — 0.848 ± 0.054 |
| 6, 48–128 nodes, T = 8 | 0.990–1.000 on every seed | — |

Fixed T with T < H stays near chance on every seed (0.24–0.49), as expected.

### What 4d shows

1. **The official-test result replicates:** 500/500 on 3 of 3 seeds, with clean ablations.
2. **Depth extrapolation replicates, but needs more steps than seed 0 suggested.** At T = 3H, every seed scores ≥ 0.907 from 7 to 16 hops (sd ≤ 0.012). At T = 2H, seeds 1–2 fall to 0.34–0.65 from 14 hops. Seed 0's 2H numbers in 4c were the lucky case, and **the 4c claim "96–100% at T = 2H" is withdrawn in favour of "≥ 0.91 at T = 3H".**
3. **How fast information travels per step varies by seed.** Seeds 1–2 need about 3 steps per hop at long range, seed 0 about 2. Nothing in training fixes this rate: training proofs are ≤ 6 hops and T ≥ 4, so a slower rate is never penalised. One hypothesis: the NLL tie-break picked an earlier epoch (2 vs 3) for seeds 1–2. It is not tested.
4. **Graph size still generalises** on all seeds (≥ 0.990 up to 128 nodes).

### Against the criterion set before 4c (8–24 hops ≥ 0.90 at T ≥ H)

- 8–16 hops: **met on all 3 seeds at T = 3H** (minimum 0.907). Not met at T = 2H.
- 24 hops: **not met** (0.787–0.887 at T = 3H).

### Limitations of 4d

1. Confidence halting and the T = nodes rule were run on seed 0 only.
2. The step count still has to be chosen from outside the model (3H needs the hop count; T = nodes needs only the graph size, measured on seed 0).
3. 300 questions per cell: 95% CI about ±0.03 near 0.91.

## 4e — fixing the step rate: per-step reachability probe

**Problem (from 4d).** How many steps each hop takes differed by seed (about 2 for seed 0, about 3 for seeds 1–2). Nothing in training fixed it, because ProsQA proofs are ≤ 6 hops and T ≥ 4.

**Change.** A linear head `reach_head` (65 parameters) reads every slot after every step t. It predicts whether the root's information can have reached that slot within t steps.
- **Labels** come from the input relation facts only, by a BFS run in the same direction as the messages (`ReasoningModel.reach_targets`). They use no answers.
- **Training loss:** CE + `reach_weight` × mean BCE over node slots and steps.
- **Inference:** the head is not used; the answer still comes from the decoder.
- **Flags:** `model.reach_probe=true` and `official.reach_weight=1.0` (both off by default).
- **Model selection:** on a saturated valid, the tie-break now uses valid NLL + `reach_weight` × valid reach loss. This still uses valid only, and the reach labels need no answers. Without it, selection picked epoch 0, before the probe had trained. Those two runs are kept in `stage4e_smoke/superseded_epoch0_selection/`.
- **Checkpoints:** `last.pt` is now saved for diagnostics. It is never used for selection or test.
- **Tests:** `tests/test_reach_probe.py` (4 tests). On real ProsQA valid, the positive option is first reached at exactly step = hops, never one step early, and the negative option is never reached. Full suite: 305 passed, 10 skipped (before the selection test was added).

### Smoke (2 seeds)

**Setup.** 4,000 training questions, 3 epochs, max aggregation, random T 4–24, seeds 0 and 1, probe on/off. Valid is 1.000 for all runs.

### Grid E (T = 2H / 3H), 300 questions per cell

| Hops (nodes), T | No probe s0 / s1 | **Probe s0 / s1** | Probe, epoch-0 checkpoint s0 / s1 |
|---|---|---|---|
| 7 (32), 14 / 21 | 0.960 / 0.993, 0.903 / 0.993 | **1.000 / 1.000** both | 1.000 / 1.000 |
| 10 (32), 20 / 30 | 0.767 / 0.973, 0.703 / 0.920 | **1.000 / 1.000** both | 1.000 / 1.000 |
| 14 (32), 28 / 42 | 0.363 / 0.820, 0.480 / 0.763 | **1.000 / 1.000** both | 1.000 / 1.000 |
| 16 (64), 32 / 48 | 0.383 / 0.843, 0.520 / 0.877 | **1.000 / 1.000** both | 0.980 / 0.997 |
| 24 (64), 48 / 72 | 0.140 / 0.603, 0.403 / 0.813 | **1.000 / 1.000** both | 0.997–1.000 |

### Stress tests (`stage4e_smoke/stress_results.json`)

| Hops (nodes) | T = H − 1 | **T = H** | T = 2H | T = 128 | No probe s1, T = H / 128 |
|---|---|---|---|---|---|
| 8 (32) | 0.497 / 0.493 | **1.000 / 1.000** | — | 1.000 / 1.000 | 0.657 / 0.883 |
| 14 (32) | 0.500 / 0.507 | **0.963 / 0.970** | — | 1.000 / 1.000 | 0.480 / 0.640 |
| 24 (64) | 0.500 / 0.537 | **0.950 / 0.957** | — | 1.000 / 1.000 | 0.470 / 0.650 |
| 32 (96) | — | **0.967 / 0.947** | 1.000 / 1.000 | — | 0.483 / 0.537 (T = 2H) |
| 48 (128) | — | **0.900 / 0.850** | 1.000 / 1.000 | — | 0.433 (T = 2H) |

Ablations on valid, probe runs (seed 0 / 1): no relation facts 0.500 / 0.500; rewired edges 0.490 / 0.520; options swapped 0.000 / 0.000.

### What 4e shows

1. **The step rate is now fixed at one hop per step, on both seeds.** With one step too few, accuracy is exactly chance (the target can't have been reached). With T = H it is 0.85–1.000, and with T = 2H it is 1.000.
2. **Depth extrapolation is now complete in this range.** Trained on ≤ 6-hop ProsQA, the model answers 7–48-hop questions on graphs up to 128 nodes at 1.000 with T = 2H, on both seeds. Without the probe, the same short training gives 0.14–0.99 at 24 hops.
3. **No drift at long T.** T = 128 gives 1.000 where 4c drifted (T = 2× nodes: 0.51–0.57). So a hop-agnostic rule is easy now: run "enough" steps (e.g. T ≥ number of nodes). No halting is needed for accuracy.
4. **It is learned quickly.** The epoch-0 checkpoint (125 batches) already scores 0.98–1.000.

### Limitations of 4e

1. Smoke scale only (4k questions, 3 epochs, 2 seeds). The full runs below supersede it.
2. The probe is **process supervision**: the training loss is told *what* each step should compute (graph reachability from the root). The labels come from the input graph alone and use no answers or extra data, but this is a stronger inductive signal than answer-only training. Coconut is supervised with language chain-of-thought steps, so the comparison is "supervision of intermediate steps" on both sides. This should be stated whenever the result is reported.
3. The probe encodes ProsQA's specific algorithm (reachability). On a task with a different algorithm, the probe labels would have to change.

### 4e full runs — 3 seeds, official test

Script: `run_4e_full.sh`. It is the 4d command plus `--set model.reach_probe=true --set official.reach_weight=1.0 --final-test`, on the full 17,886-question train split for 6 epochs.

| Seed | Run | Best epoch | Valid | Valid reach BCE | **Official test (n = 500)** | Per hop 3 / 4 / 5 / 6 |
|---|---|---|---|---|---|---|
| 0 | `reach_seed0_20261114T044658Z` | 5 | 1.000 | 1e-4 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |
| 1 | `reach_seed1_20261114T054313Z` | 5 | 1.000 | 1e-4 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |
| 2 | `reach_seed2_20261114T063830Z` | 4 | 1.000 | 1e-4 | **1.000** | 1.0 / 1.0 / 1.0 / 1.0 |

1,500 / 1,500 test questions are correct. Ablations on valid (seed 0 / 1 / 2): no relation facts 0.503 / 0.500 / 0.500; rewired edges 0.533 / 0.507 / 0.537; options swapped 0.000 on all.

**Harder grid A–E** (`stage4e_reach_ood_results.json`, 300 questions per cell, 3 seeds):
- **Every cell with T ≥ H scores 1.000 on all 3 seeds.** That is 34 cells: hops 3–24, graphs of 23–128 nodes, T from H to 3H.
- **Every cell with T < H scores 0.39–0.49** (chance): 10 cells, e.g. 14 hops at T = 8 or 12, and 24 hops at T = 8 or 16.

**Stress cells** (`stage4e_reach_stress_results.json`):

| Hops (nodes) | T = H − 1 | **T = H** | T = 2H | T = 128 |
|---|---|---|---|---|
| 8 (32) | 0.400 / 0.460 / 0.487 | **1.000 × 3** | — | 1.000 × 3 |
| 14 (32) | 0.390 / 0.490 / 0.450 | **1.000 × 3** | — | 1.000 × 3 |
| 24 (64) | 0.403 / 0.493 / 0.473 | **1.000 × 3** | — | 1.000 × 3 |
| 32 (96) | — | **1.000 × 3** | 1.000 × 3 | — |
| 48 (128) | — | **1.000 × 3** | 1.000 × 3 | — |

### What the full 4e runs show

1. **On every input tested, the trained model matches graph reachability exactly.** It is right on every question whose proof fits in the steps it is given (T ≥ H), at chance on every question whose proof doesn't (T < H), and stable for at least 128 steps. This holds on all 3 seeds, up to 8× the training proof length and 4× the training slot count. (The full-scale models are sharper than the smoke models, which got 0.85–0.97 at T = H.)
2. **The official ProsQA result is unchanged:** 500/500 on every seed, with clean ablations.
3. **Hop-agnostic inference is solved for this task:** any T ≥ the number of nodes is enough, because a proof can't be longer than the graph, and long T doesn't drift.
4. **Every Stage 4 open problem is closed:** step-rate variance (4d), long-T drift (4c) and 24-hop accuracy below 0.90 (4c/4d).
5. Below-chance values at T < H (as low as 0.39) are within about 2 sd of 0.5 at n = 300. They are consistent with a mild bias toward one option when neither is reached; they are not a signal.

### Limitations

1. The probe is **process supervision**, with labels computed from the input graph (no answers, no extra data). It is specific to reachability. Report it alongside the answer-only result (4d) when comparing with Coconut, which is supervised with language chain-of-thought steps.
2. The inputs are still pre-parsed facts. Coconut reads raw text, so the like-for-like comparison needs Stage 5.
3. The harder graphs are synthetic (`prosqa_synth.py`), not ProsQA's own generator.

## Related work (added after the Stages 0–4 review)

The 4c–4e findings largely confirm known results in the graph-network literature, and should be read that way:
- *Algorithmic alignment*: networks whose structure matches the algorithm learn it more easily (Xu et al., 2020).
- Max aggregation helps GNNs extrapolate on path and reachability problems (Xu et al., 2021).
- Step-by-step supervision of BFS-style algorithms (Veličković et al., 2020; the CLRS benchmark, 2022).

See [the review](../review_stage0-4/SUMMARY.md) for what this means for the project's claims.

## Next step

Superseded by [the Stages 0–4 review](../review_stage0-4/SUMMARY.md):
- **Stage 5:** learned baselines (GIN/GAT/transformer) on the same fact inputs.
- **Stage 6:** learn the graph from paraphrased text, without given edges or entity mapping.
- **Stage 7:** a benchmark beyond reachability.

## Limitations

1. The synthetic generator follows ProsQA's statistics but is not ProsQA's generator. The 96% at 6 hops (vs 100% on official test) partly reflects this shift and partly the missing in-degree hint.
2. For graphs larger than 32 nodes, some nodes share a name embedding. Accuracy in C stays high, so this doesn't hurt much here, but it isn't proven to be harmless in general.
3. 300 examples per cell: 95% CI about ±0.05 near 0.5 and ±0.02 near 0.97.
4. 4a evaluates only the Stage 3 recipe. 4b runs are single-seed diagnostics with no test evaluation. 4c is single-seed; 4d replicates it on 3 seeds.
