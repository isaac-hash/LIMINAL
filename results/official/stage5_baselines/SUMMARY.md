# Stage 5 — Learned baselines (Phase A screening + Phase B, 3 seeds)

**Status (2026-11-14):** Complete. Phase A (§1–6) screened 8 baselines on seed 0. Phase B (§7–11) ran seeds 1–2 for B4, B5 and B7 and scored the official test once per final run.

**Headline:**
- **On the official test, a size-matched GIN does as well as LIMINAL.** B4 and B5 are GINs with max aggregation and one weight-tied layer; B5 also has LIMINAL's probe. Both score **500/500 on every seed**, as LIMINAL does. The transformer that gets no edges (B7) scores 0.668–0.676, and 0.52–0.54 on the in-degree-tied subset, i.e. shortcut level.
- **Answer-only training: the baseline beats LIMINAL.** B4 scores ≥0.990 on every depth cell at T = 2H and 3H on all 3 seeds, up to 24 hops. LIMINAL 4d at 24 hops scored 0.52 ± 0.29 (2H) and 0.85 ± 0.05 (3H).
- **With the probe, the two are tied on 2 of 3 seeds.** B5 equals LIMINAL 4e everywhere when T ≥ 2H. When the model gets exactly as many steps as hops (T = H), B5 seed 1 fails at ≥ 14 hops (0.52–0.69), while LIMINAL 4e was 1.000 on all 3 seeds. That is the only advantage for LIMINAL found anywhere in the grid: one seed in three, at one step budget.
- **The pre-registered criterion for "LIMINAL adds something" is not met.** On ProsQA-style reachability over a given graph, **LIMINAL ≈ a same-size aligned GNN** (max aggregation, weight tying, and the same step-wise probe). There is a weak hint that LIMINAL keeps one hop per step more reliably across seeds (see §10).

Plan: [PROPOSAL.md](PROPOSAL.md). It was not edited after the results came in.

# Part 1 — Phase A (screening, seed 0)

---

## 1. What was done

| Step | What | Output |
|---|---|---|
| Build | `src/models/baselines.py`: GIN (sum/max), GAT, slot transformer. Each processor can be **tied** (one layer reused for T steps, so T can change at inference) or **untied** (stacked layers, fixed depth). A `model.processor` switch selects it; the default `liminal` leaves existing runs and the frozen model unchanged. Encoder, edges `E_0`, query readout, decoder, reach probe, trainer and selection rule are shared with LIMINAL. | code |
| Tests | `tests/test_baselines.py`, 26 tests, written before any run: parameter budget and widths, permutation equivariance, graph models only use real edges and pass messages in LIMINAL's direction, the transformer ignores edges, tied vs untied step counts, end-to-end training with the probe, checkpoint round trip, growing to 64 slots, LIMINAL default unchanged. Full suite: 336 passed, 10 skipped. | tests |
| LR sweep | 8 models × LR {0.0003, 0.001, 0.003}, 4,000 training questions, 3 epochs, seed 0 | `lr_sweep/`, `lr_sweep.json` |
| Screening | Each model at its chosen LR: full training split (17,886), seed 0, 6 epochs, patience 3, NLL tie-break 0.1. Tied models train with random T in 4–24, like LIMINAL 4c–4e. | `screen/` |
| Evaluation | Valid, the in-degree-tied valid subset, the Stage 4 harder grid (cells A, C, E), stress cells (S), ablations. Untied models are scored once per (hops, nodes) pair at their fixed depth. | `screening_ood_results.json`, `screening_ablations.log` |

Wall time: **1.82 h** in total, against an estimate of 11–12 h. The baselines are cheaper per epoch than LIMINAL, and several runs stopped early.

**The test split was not touched.**

### The eight baselines

All processors are matched to LIMINAL's processor size of 38,466 parameters, within 2%. Full models have 70.5k–71.3k parameters, against LIMINAL's 70.5k.

| ID | Processor | Steps | Width | Processor params | Probe | Chosen LR |
|---|---|---|---|---|---|---|
| B1 | GIN, sum | 8 separate layers | 36 | 38,696 | — | 0.001 |
| B2 | GIN, max | 8 separate layers | 36 | 38,696 | — | 0.003 |
| B3 | GAT, 4 heads | 8 separate layers | 36 | 38,976 | — | 0.003 |
| B4 | GIN, max | 1 tied layer, T variable | 296 | 38,377 | — | 0.003 |
| B5 | GIN, max | 1 tied layer, T variable | 296 | 38,377 | ✓ | 0.003 |
| B6 | GIN, max | 8 separate layers | 36 | 38,696 | ✓ (per layer) | 0.003 |
| B7 | slot transformer, **no edges** | 4 separate layers | 24 | 38,784 | — | 0.0003 |
| B8 | slot transformer, **no edges** | 1 tied layer, T variable | 100 | 39,184 | ✓ | 0.001 |

---

## 2. Decisions and deviations

1. **LR selection rule.** The proposal said "pick by valid select loss". The script ranks by valid accuracy first and uses select loss only as a tie-break. This changed nothing for the graph models, which were all at valid 1.000 at their two best rates, so select loss decided. B3 at 0.0003 (0.9967) was excluded either way. For B7 and B8, accuracy and loss disagree slightly, but every rate is at the in-degree-shortcut level (0.65–0.70), so the choice doesn't matter.
2. **The proposal's "identical outputs to the frozen model" test** is covered by `tests/test_frozen_model.py`, which checks the frozen model against its source run on valid, together with `test_liminal_default_unchanged`. No separate test was added.
3. **Fixed widths.** The widths come from `auto_width`, closest to 38,466 processor parameters, and are fixed in both the script and the tests.
4. **Cell set.** Phase A used the proposal's subset (A, C, E, S). Cell B (sum-model depth sweep at fixed T) and cell D were left out because they add nothing for these models.

### Something to watch in Phase B: B4 collapsed after epoch 0

| Epoch | Valid acc | Valid NLL |
|---|---|---|
| 0 | 1.000 | 2.8e-06 (selected) |
| 1–3 | 0.500 | 0.693 (constant output) |

The run stopped early at epoch 3. The selected checkpoint is from epoch 0, which is legitimate (selected on valid), so every B4 result below comes from a model trained for one epoch. LR 0.003 is the top of the sweep, and a width-296 tied layer seems to be on the edge of stability. B5 used the same LR and did not diverge; its probe loss may act as a regulariser. **Decision needed before Phase B:** keep the pre-registered LR (0.003) for B4 seeds 1–2, accepting that a seed might diverge before it learns, or rerun B4 at 0.001. At 0.001 the sweep also gave valid 1.000, but this would be a documented deviation.

---

## 3. Results

### Valid and in-degree-tied subset (best checkpoint)

Shortcut reference: predicting the option with higher in-degree scores about 0.67 on valid. The tied subset (98 of 300 valid questions, equal option in-degrees) removes that shortcut.

| | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |
|---|---|---|---|---|---|---|---|---|
| Valid | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.680 | 0.683 |
| Tied subset | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.541 | 0.551 |
| Untied subset | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | ≈0.75* | ≈0.75* |

\* From the last epoch's log row. For the best checkpoint it is (0.680·300 − 0.541·98)/202 ≈ 0.75 for B7, and similar for B8.

### Ablations on valid (expected: no edges ≈0.5, rewired ≈0.5, swapped ≈1 − normal)

| | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |
|---|---|---|---|---|---|---|---|---|
| No relation facts | 0.513 | 0.500 | 0.523 | 0.503 | 0.500 | 0.490 | 0.500 | 0.500 |
| Edges rewired | 0.473 | 0.447 | 0.430 | 0.507 | 0.467 | 0.517 | **0.677** | **0.697** |
| Options swapped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.350 | 0.320 |

The ablations are clean for all graph models. The transformers keep their accuracy when edges are rewired, because they never see `E_0`. `verify_ablations.py` rewires by replacing one endpoint of each relation fact (`key`) with a random entity. So whatever cue the transformers use survives that change and must come from the other endpoint, for example how often an option appears in the facts. It is not graph structure. Removing all relation facts drops them to chance. Which count-type cue they use was not investigated further.

### Harder grid (300 questions per cell; synthetic graphs with option in-degrees equalised, so the shortcut doesn't work)

**Untied models** (fixed depth: 8 layers; 4 for B7):

| Cell | B1 | B2 | B3 | B6 | B7 |
|---|---|---|---|---|---|
| A 3–6 hops, 23 nodes | 1.00 / 1.00 / 1.00 / 0.93 | 1.00 / 1.00 / 1.00 / 0.96 | 1.00 / 1.00 / 1.00 / 0.97 | 1.00 × 4 | 0.47–0.53 |
| C 6 hops, 48–128 nodes | 0.97–0.99 | 0.96–0.99 | 0.97–0.98 | 1.00 × 4 | 0.49–0.55 |
| E 7 / 8 hops | 0.67 / 0.53 | 0.68 / 0.54 | 0.93 / 0.88 | **1.00 / 1.00** | 0.51 / 0.48 |
| E 10 / 12 / 14 hops | 0.49–0.52 | 0.54–0.55 | 0.70–0.72 | 0.49–0.50 | 0.48–0.58 |
| E 16 / 24 hops (64 nodes) | 0.54 / 0.56 | 0.59 / 0.57 | 0.71 / 0.70 | 0.52 / 0.60 | 0.49 / 0.51 |
| S 32 hops (96) / 48 (128) | 0.55 / 0.53 | 0.61 / 0.65 | 0.70 / 0.71 | 0.61 / 0.62 | 0.42 / 0.49 |

**Tied models**, scored at several step counts T. LIMINAL 4e, 3 seeds, is shown for reference.

| Cell | B4 | B5 | B8 | LIMINAL 4e (3 seeds) |
|---|---|---|---|---|
| A 3–6 hops, T = 8 | 1.000 / 1.000 / 1.000 / 0.997 | 1.000 × 4 | 0.46–0.51 | 1.000 |
| C 6 hops, 48–128 nodes, T = 8 | 1.000 × 4 | 1.000 × 4 | 0.48–0.55 | 1.000 |
| E 7–14 hops (32 nodes), T = 2H and 3H | 1.000 × 10 | 1.000 × 10 | 0.48–0.53 | 1.000 |
| E 16 hops (64), T = 2H / 3H | 1.000 / 1.000 | 1.000 / 1.000 | 0.49 / 0.50 | 1.000 |
| E 24 hops (64), T = 2H / 3H | 0.997 / 1.000 | 1.000 / 1.000 | 0.50 / 0.50 | 1.000 |
| S 8 hops (32), T = H−1 / **H** / 128 | 0.263 / **0.563** / 1.000 | 0.500 / **1.000** / 1.000 | ≈0.49 | 0.40–0.49 / **1.000** / 1.000 |
| S 14 hops (32), T = H−1 / **H** / 128 | 0.183 / **0.173** / 1.000 | 0.500 / **1.000** / 1.000 | ≈0.49 | 0.39–0.49 / **1.000** / 1.000 |
| S 24 hops (64), T = H−1 / **H** / 128 | 0.243 / **0.230** / 1.000 | 0.500 / **1.000** / 1.000 | ≈0.51 | 0.40–0.49 / **1.000** / 1.000 |
| S 32 hops (96), T = **H** / 2H | **0.250** / 1.000 | **1.000** / 1.000 | ≈0.50 | **1.000** / 1.000 |
| S 48 hops (128), T = **H** / 2H | **0.290** / 1.000 | **1.000** / 1.000 | ≈0.52 | **1.000** / 1.000 |

For reference, LIMINAL 4d (no probe, 3 seeds) scored ≥0.91 at T = 3H for 7–16 hops and 0.79–0.89 at 24 hops. T = 2H held past 12 hops only for seed 0.

---

## 4. What the results show

1. **B5 matches LIMINAL 4e (seed 0).** A GIN with max aggregation, one tied layer and the same probe reproduces the whole 4e pattern:
   - 1.000 on every harder cell with T ≥ H, up to 48 hops on 128 nodes;
   - chance when T = H − 1;
   - no drift at T = 128.

   One difference: B5 is at exactly 0.500 when T = H − 1, while LIMINAL scores 0.39–0.49. Both are at chance, and neither can reach the target in H − 1 steps. LIMINAL's message MLP, edge gating and GRU update are therefore not needed for this behaviour. Max aggregation, weight tying and step-wise reachability supervision are enough, as the review predicted.
2. **B4 extrapolates at least as well as LIMINAL 4d**, after one epoch of training. At T = 2H and 3H it scores ≥0.997 up to 24 hops, which is better than LIMINAL 4d at 24 hops. One seed isn't enough to call it better.
3. **Without the probe, B4 runs at fewer than one hop per step.** At T = H it scores 0.17–0.56, below chance, so it consistently prefers the wrong option when it hasn't had enough steps. With T ≥ 2H it is perfect. This is the same step-rate problem LIMINAL 4d had. In both models the probe fixes it, so the probe (process supervision), not the architecture, sets the step rate of one hop per step.
4. **Weight tying is necessary for depth extrapolation.**
   - B6 (8 separate layers + probe) is 1.000 up to exactly 8 hops, then drops straight to chance at 10 hops. It can't run more steps than it has layers.
   - B1 and B2 (no probe) already degrade at 6–7 hops.
   - B3 (GAT) degrades more gently, to about 0.70 on 10–48-hop cells. That is above chance on graphs where the in-degree shortcut doesn't work, so it must be using some other partial cue. This is not explained yet, and it is not a route to exact reachability.
5. **The given edges are what makes the task solvable here.** Both transformers (B7, B8), which get the same slot contents but no `E_0`, only learn the in-degree shortcut:
   - 0.68 on valid, 0.54–0.55 on the tied subset;
   - chance on every synthetic cell, where the option in-degrees are equalised;
   - unaffected by rewiring the edges, so the cue is a count over facts, not graph structure.

   Attention over `V_0` did not recover the graph at this size and training budget.

### Pre-registered predictions

| Prediction | Phase A (seed 0) |
|---|---|
| B2, B4, B5 reach 500/500 on ProsQA test | Not testable yet (test is scored in Phase B). All three are at valid 1.000, and 1.000 on the tied subset. |
| B4 extrapolates in depth about as well as L4d | **Holds**, and B4 is at least as good: ≥0.997 at T = 2H/3H up to 24 hops. Only one seed, and the checkpoint is from epoch 0. |
| B5 matches L4e (1.000 when T ≥ hops, to 48 hops) | **Holds on every cell.** → "LIMINAL ≈ an aligned GNN" on given-graph reachability |
| Untied models fail beyond their layer count | **Holds** (B6 drops from 1.000 at 8 hops to chance at 10; B1, B2, B3 degrade sooner) |
| B7 is below the graph models on deep cells | **Holds**: chance everywhere, even in distribution it only reaches the shortcut level |

### Criterion for "LIMINAL adds something"

LIMINAL would have to beat **every** baseline beyond the 95% CI on at least one harder cell family, on all 3 seeds. On seed 0, B5 scores 1.000 everywhere LIMINAL 4e does, so no margin is possible. The criterion can only be met if B5 fails on seeds 1–2. **The provisional conclusion is that, with the graph given, LIMINAL matches an aligned GNN (GIN-max, tied, with the same probe) on ProsQA-style reachability.**

---

## 5. Limitations

- **One seed.** Every baseline result is seed 0. LIMINAL 4d showed that step rate can vary by seed.
- B4's selected checkpoint comes from epoch 0, followed by divergence (see §2).
- The B3 result of about 0.70 on deep cells is not explained.
- The transformers are capacity- and budget-matched to the graph models (~38k processor params, 6 epochs). A much larger transformer, or one with edge tokens, might recover the graph. B7 and B8 show that at this budget the given edges are what does the work. They do not show that no transformer could recover the graph.
- The probe uses labels computed from the input graph (process supervision), for B5/B6/B8 just as for LIMINAL 4e.
- All of this concerns given-graph reachability with pre-parsed facts. It says nothing about learning the graph from text (Stage 6) or about tasks beyond reachability (Stage 7).

---

## 6. Next steps (as written at the end of Phase A)

**Phase B** (needed approval; approved 2026-11-14 with B4 kept at LR 0.003). These are the pre-registered rules:
- Seeds 1 and 2 for **B4, B5, B7**. No other baseline qualifies: the only baselines at valid 1.000 with ≥0.90 on a ≥10-hop cell are B4 and B5. The best untied model on such a cell is B3 at 0.72.
- **Official test, scored once per final run**, for all 3 seeds of B4, B5 and B7: 9 scorings, the seed-0 screening runs included, via `scripts/final_test_checkpoint.py`.
- Full grid and stress cells on every seed. The final SUMMARY reports the 3-seed mean ± sd, 95% CIs, and the criterion check.
- Estimated cost: 6 training runs, roughly 10–15 min each from Phase A timings (B5 took 15 min), plus evaluation, **about 2–3 h** in total.
- Open decision: B4's LR for seeds 1–2 (see §2).

**After Phase B:** if the provisional conclusion holds, record "LIMINAL ≈ aligned GNN on given-graph reachability" as the Stage 5 result. Then move to **Stage 6** (learn the graph from text, with no given edges or entity mapping). Stage 6 is where an architectural difference could still show up, because the processor would then have to work on a noisy, learned `E`.

# Part 2 — Phase B (3 seeds, official test)

## 7. What was done

- **Training:** `scripts/stage5_phase_b.py` trained seeds 1 and 2 of **B4, B5 and B7** (6 runs) into `phase_b/`.
  - Recipe identical to the seed-0 screening runs. LRs come from `lr_sweep.json` (B4 0.003, B5 0.003, B7 0.0003). B4 stayed at 0.003 as pre-registered, approved by the user.
  - The seed-0 screening runs are the seed-0 final runs.
- **Official test:** scored **once** per final run, 9 runs, via `scripts/final_test_checkpoint.py` (which refuses a second scoring). Log: `phase_b_test.log`.
- **The in-degree-tied subset of test** (160 of 500) was computed afterwards from the predictions saved in each `test_results.json`. No checkpoint was run on test again. The first attempt counted in-degrees on direction-reversed records, which wrongly marked all 500 as tied. It was redone on forward records, as `indegree_info` requires.
- **Evaluation:** full grid + stress cells on all 9 runs (`stage5_ood_results.json`), and ablations on the 6 new runs (`phase_b_ablations.log`). Seed-0 ablations are in `screening_ablations.log`.
- **Wall time:** 1.55 h (training 58 min, test < 1 min, evaluation 33 min).

**B4's divergence did not recur.** On seed 1, valid went 0.803 → 1.000 from epoch 1 on. On seed 2 it was 1.000 from epoch 0. Both ran all 6 epochs without collapsing. Seed 0 (selected at epoch 0, then diverged) stays as it is.

## 8. Results

### Official test (n = 500, scored once)

| Model | Seed 0 | Seed 1 | Seed 2 | Tied subset (n = 160), seeds 0/1/2 | Untied subset (n = 340) |
|---|---|---|---|---|---|
| B4 GIN-max tied | **1.000** | **1.000** | **1.000** | 1.000 / 1.000 / 1.000 | 1.000 × 3 |
| B5 GIN-max tied + probe | **1.000** | **1.000** | **1.000** | 1.000 / 1.000 / 1.000 | 1.000 × 3 |
| B7 transformer, no edges | 0.668 | 0.676 | 0.668 | 0.519 / 0.544 / 0.531 | 0.738 / 0.738 / 0.732 |
| *LIMINAL 4d / 4e (reference)* | 1.000 | 1.000 | 1.000 | — | — |

At 1.000 with n = 500, the 95% Wilson lower bound is 0.992.

### Ablations on valid (seeds 1 / 2; seed 0 in §3)

| | B4 | B5 | B7 |
|---|---|---|---|
| No relation facts | 0.500 / 0.500 | 0.500 / 0.497 | 0.500 / 0.497 |
| Edges rewired | 0.490 / 0.523 | 0.470 / 0.490 | 0.647 / 0.677 |
| Options swapped | 0.000 / 0.000 | 0.000 / 0.000 | 0.337 / 0.323 |

These are clean, and the same pattern as seed 0.

### Harder grid, seeds 0 / 1 / 2 (300 questions per cell; 95% CI about ±0.013 at 1.000 and ±0.057 near 0.5)

| Cell | B4 (no probe) | B5 (probe) | LIMINAL 4d (no probe) | LIMINAL 4e (probe) |
|---|---|---|---|---|
| A 3–6 hops, T = 8 | ≥0.997 on all | 1.000 × 3 | 0.98–1.00 | 1.000 × 3 |
| C 6 hops, 48–128 nodes, T = 8 | 1.000 × 3 | 1.000 × 3 | 0.99–1.00 | 1.000 × 3 |
| E 7–10 hops, T = 2H / 3H | ≥0.997 on all | 1.000 × 3 | 0.977–1.000 | 1.000 × 3 |
| E 12 hops, T = 2H / 3H | 1.000 × 3 / 1.000 × 3 | 1.000 × 3 | 0.940 ± 0.044 / 0.977 ± 0.012 | 1.000 × 3 |
| E 14 hops, T = 2H / 3H | 1.000 × 3 / 1.000, 1.000, 0.990 | 1.000 × 3 | **0.728 ± 0.202** / 0.914 ± 0.011 | 1.000 × 3 |
| E 16 hops, T = 2H / 3H | 1.000 × 3 / 1.000, 1.000, 0.993 | 1.000 × 3 | **0.623 ± 0.310** / 0.967 ± 0.009 | 1.000 × 3 |
| E 24 hops, T = 2H / 3H | 0.997, 1.000, 1.000 / 1.000, 1.000, 0.993 | 1.000 × 3 | **0.524 ± 0.294** / 0.848 ± 0.054 | 1.000 × 3 |
| S T = 128 (8, 14, 24 hops) | ≥0.987 on all | 1.000 × 3 | — | 1.000 × 3 |
| S T = 2H (32 / 96, 48 / 128) | ≥0.997 on all | 1.000 × 3 | — | 1.000 × 3 |

**Exactly as many steps as hops (T = H).** This needs one hop per step:

| Hops (nodes) | B4 | **B5** | LIMINAL 4e |
|---|---|---|---|
| 8 (32) | 0.563 / 0.930 / 0.757 | 1.000 / 1.000 / 1.000 | 1.000 × 3 |
| 14 (32) | 0.173 / 1.000 / 0.393 | 1.000 / **0.693** / 1.000 | 1.000 × 3 |
| 24 (64) | 0.230 / 1.000 / 0.487 | 1.000 / **0.570** / 1.000 | 1.000 × 3 |
| 32 (96) | 0.250 / 0.997 / 0.490 | 1.000 / **0.557** / 1.000 | 1.000 × 3 |
| 48 (128) | 0.290 / 1.000 / 0.503 | 1.000 / **0.523** / 1.000 | 1.000 × 3 |

**One step short (T = H − 1).** Should be at chance:

| Hops | B4 | B5 | LIMINAL 4e |
|---|---|---|---|
| 8 | 0.263 / 0.263 / 0.290 | 0.500 / **0.117** / 0.233 | 0.400 / 0.460 / 0.487 |
| 14 | 0.183 / 0.373 / 0.370 | 0.500 / 0.350 / 0.500 | 0.390 / 0.490 / 0.450 |
| 24 | 0.243 / 0.410 / 0.483 | 0.500 / 0.500 / 0.500 | 0.403 / 0.493 / 0.473 |

Below-chance scores mean the model systematically picks the wrong option when it can't reach the target.

**B7** is at chance (0.42–0.58) on every harder cell on all 3 seeds.

## 9. What the results show

1. **On ProsQA itself, the processor doesn't matter as long as it is aligned.** B4 and B5 match LIMINAL's 500/500 on every seed, including the in-degree-tied subset. The edge-free transformer stays at the shortcut level: 0.67 overall, 0.52–0.54 tied. ProsQA test can't tell an aligned GNN from LIMINAL.
2. **Without the probe, the plain GIN extrapolates better than LIMINAL.**
   - At T = 2H, B4 scores ≥0.997 on every seed up to 24 hops. LIMINAL 4d falls to 0.52 ± 0.29 at 24 hops, with two of its seeds at 0.34–0.37.
   - At T = 3H, B4 is ≥0.990 everywhere, against LIMINAL 4d's 0.85 ± 0.05 at 24 hops.
   - So LIMINAL's message MLP, edge gating and GRU update don't help depth extrapolation here; in this setting they hurt it.
   - Possible reasons, not tested: B4's single wide layer (width 296), or the GIN's LayerNorm keeping state magnitudes stable over many steps.
3. **Without the probe, step rate varies by seed (B4).** This is the same as LIMINAL 4d. At T = H, B4 seed 1 runs at about one hop per step (≥0.997 from 14 hops on). Seeds 0 and 2 are slower and score below chance (0.17–0.50). Answer-only training doesn't fix how many hops a step covers, for either architecture.
4. **With the probe, both architectures usually learn exactly one hop per step, but B5 not on every seed.**
   - B5 seeds 0 and 2 are 1.000 at T = H on every depth up to 48 hops, the same as LIMINAL 4e.
   - B5 seed 1 is 1.000 at T = H for 8 hops but falls to 0.52–0.69 from 14 hops on. It is also well below chance at T = H − 1 for 8 hops (0.117), so it moves slightly faster than one hop per step early and drifts later.
   - With T ≥ 2H, seed 1 is perfect, so it still computes reachability correctly; only its step calibration is off.
   - LIMINAL 4e was exact on all 3 seeds, and its T = H − 1 cells stay near chance (0.39–0.49) rather than below it.
5. **Phase A conclusions that held on 3 seeds:** tying is necessary for depth extrapolation, and the given edges carry the task. B7 is at chance on every harder cell, every seed.

## 10. Pre-registered predictions and criterion, final

| Prediction | Result (3 seeds) |
|---|---|
| B2, B4, B5 reach 500/500 on ProsQA test | **Holds for B4 and B5** (500/500 × 3 each). B2 got no extra seeds under the Phase B rule; its seed 0 has valid 1.000 and was not scored on test. → ProsQA can't tell aligned processors apart. |
| B4 extrapolates in depth about as well as L4d | **False, in B4's favour.** B4 is clearly better at T = 2H and 3H beyond 12 hops. At 2H the gap is 0.35–0.66 against LIMINAL 4d seeds 1–2 (14–24 hops), and 0.14 against seed 0 at 24 hops. At 3H the gap is 0.09 at 14 hops and 0.11–0.21 at 24 hops, all beyond the CI. The pre-registered reading of "false" was "LIMINAL's message MLP or GRU contributes". The direction found is the opposite: they contribute nothing positive, and LIMINAL without the probe is worse. |
| B5 matches L4e (1.000 when T ≥ hops, to 48 hops) | **Holds for T ≥ 2H on all seeds, and for T = H on 2 of 3 seeds.** It fails at T = H on seed 1 from 14 hops on. |
| Untied models fail beyond their layer count | Holds (Phase A, seed 0). |
| B7 is below the graph models on deep cells | **Holds on all 3 seeds** (chance everywhere). |

**Criterion:** "LIMINAL beats **every** baseline by more than the 95% CI on at least one harder cell family, on all 3 seeds." I read this per seed: LIMINAL seed *s* against every baseline seed *s*, for *s* = 0, 1, 2, the only reading the proposal's wording supports.

- At T = H for ≥ 14 hops, LIMINAL 4e beats B5 only on seed 1, by +0.31 to +0.48. On seeds 0 and 2 they are tied at 1.000.
- No other cell family shows LIMINAL ahead of B5.
- So the **criterion is not met.**

As the proposal required, said plainly: **on reachability over a given graph, LIMINAL matches an aligned GNN of the same size.** Its accuracy, in-distribution and in depth extrapolation, is explained by max aggregation, weight tying and step-wise reachability supervision. Its own message function and GRU update are not needed. Without the probe, they do worse than a GIN.

**Weak, not significant:** LIMINAL 4e kept exact one-hop-per-step behaviour on 3 of 3 seeds, B5 on 2 of 3. With 3 seeds this could easily be chance: Fisher's exact test gives p = 1.0 for 3/3 vs 2/3. Showing it would take many more seeds of both models, and it only matters if exact step calibration (T = H) is itself a goal.

## 11. Limitations

- 3 seeds per model. The seed-1 B5 result shows that seed variance at T = H is large.
- Only B4, B5 and B7 got extra seeds, as pre-registered. B1, B2, B3, B6 and B8 are seed 0 only, and none of them was scored on test.
- B4 seed 0's checkpoint comes from epoch 0 (§2). Seeds 1 and 2 trained normally, and the conclusions don't depend on seed 0.
- The comparison with LIMINAL uses the Stage 4d/4e runs. Same data, cells and selection rule, but the runs were done at different times.
- The probe is process supervision with labels from the input graph, for B5 as for LIMINAL 4e.
- Everything here assumes the graph is given as parsed facts. Learning the graph (Stage 6) and tasks beyond reachability (Stage 7) are untested.
- The transformers are matched in size and budget. A larger one, or one with edge tokens, wasn't tried.

## 12. Next steps

1. **Record the Stage 5 result:** "LIMINAL ≈ aligned GNN on given-graph reachability; without the probe a plain GIN extrapolates better." Done: README, CLAUDE.md and memory are updated.
2. **Stage 6, learn the graph from text**, with no given edges or entity mapping, on paraphrased or noisy text. This is now the main open question. Carry the Stage 5 baselines into Stage 6. A tied GIN-max (+probe) on the same learned `E` is the control that any architectural claim must beat. The processor switch (`model.processor`) already makes that a config change.
3. **Optional, cheap:** to test whether LIMINAL's 3/3 exact-step result is real, run more seeds of B5 and LIMINAL 4e and score T = H only. This matters only if exact step calibration becomes a goal.
4. **Stage 7, beyond reachability** (CLUTRR, ProofWriter/ProntoQA, MetaQA): tasks where a GIN-max isn't already aligned with the answer, so the processor could make a difference.

## Files

- Code: `src/models/baselines.py`, `scripts/stage5_phase_a.py`, `scripts/stage5_phase_b.py`, `scripts/stage5_eval.py`, `tests/test_baselines.py`
- Phase A results:
  - `lr_sweep.json`, `lr_sweep/`;
  - `screen/screen_B{1..8}_seed0_*`;
  - `screening_ood_results.json`, `screening_ablations.log`;
  - `phase_a_console.log`, `screening_eval_console.log`
- Phase B results:
  - `phase_b/final_B{4,5,7}_seed{1,2}_*`;
  - `test_results.json` in all 9 final runs;
  - `phase_b_test.log`;
  - `stage5_ood_results.json` (all 9 final runs, full grid and stress), `phase_b_ablations.log`;
  - `phase_b_console.log`, `phase_b_eval_console.log`
