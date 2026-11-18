# Stage 6 — Learn the graph from text

Plan: [PROPOSAL.md](PROPOSAL.md). LIMINAL is the model under study; the baselines are what it is measured against (proposal §1).

## Phase 6.0 — Text data and checks (2026-11-15)

**Status:** Complete. **All three 6.0 gates pass.** Phase 6A was approved and is reported below.

**Headline:**
- The ProsQA graphs now render as text at five levels (T0, T1, T1-held, T2, T3), and the generator's own inverse recovers the gold graph from every rendered example: **0 failures** on about 17,000 renders.
- A regex parser that knows only ProsQA's two original sentence forms scores **1.000 on T0** and **chance (0.45–0.52) on every paraphrased level**. So the new levels can't be solved by the original templates.
- **Shallow surface cues are at chance.** On 1,206 held-out tied questions, three probes score 0.48–0.52 at every level: a logistic regression on mention counts and positions, the same with root co-occurrence, and a mention-count rule. The 95% CI is about ±0.03.
- **Timing:** a text encoder of the planned shape costs about **3 min per epoch at T2** on this CPU. That puts a full LIMINAL text run (encoder + processor, 6 epochs) at roughly 1.2–1.5 h, so the 6A plan has to be trimmed to stay within its estimate (see "Next steps").

### 1. What was built

| File | What |
|---|---|
| `src/data/prosqa_text.py` | Renderer, levels, name pools, templates, distractors, noise, tokeniser, and the inverse parser used only for data checks |
| `tests/test_prosqa_text.py` | 15 tests: round trip at every level (valid + a 24-hop/64-node synthetic set); T0 verbatim; determinism; disjoint name pools used by the right splits; held-out templates never appear in T1 and vice versa; reversed-template counts; distractor safety; typos are edit distance 1 and unambiguous; proof steps chain from root to target; label balance; tokeniser |
| `scripts/stage6_data_checks.py` | Round trip, regex oracle, leakage probes, length stats → `data_checks.json` |
| `timing_smoke.py` | CPU timing of a text-encoder stand-in → `timing_smoke.json` |

Full test suite: 351 passed, 10 skipped.

**Test was not touched.** The checks use train and valid, and harder-grid cells generated with the same seed as Stage 4.

### 2. The levels as built

| Level | Content | Tokens per example, valid (mean / max) |
|---|---|---|
| T0 | Original ProsQA text, verbatim (original names, original order) | 218 / 312 |
| T1 | 13 "every X is a Y" templates, 4 of them with reversed argument order ("The Ys include every X", "Being a Y follows from being an X", ...). 6 person templates (1 reversed), 3 question templates, plurals, a/an, shuffled sentence order, renamed entities. | 271 / 409 |
| T1-held | T1, but every edge uses one of 4 held-out "is a" templates (2 reversed) and 2 held-out person templates (1 reversed) | 275 / 399 |
| T2 | T1 + distractor relations ("likes", "is afraid of", "wants to meet", "has heard of", "No X is mistaken for a Y", "Some Xs are not Ys") | 346 / 494 |
| T3 | T2 + typos in about 5% of entity mentions, about 10% of sentences lower-cased, about 15% with a filler prefix ("As everyone knows, ...") | 366 / 541 |

Harder grid at T2: 6 hops / 23 nodes ≈ 266 tokens; 24 / 64 ≈ 737; 48 / 128 ≈ 1,503; 6 / 128 ≈ 1,751 (max 1,925).

**Decisions made while building, and why:**
1. **Name pools.**
   - Concept names: 3,000 pseudo-words, generated with a fixed seed and 8 different endings ("-pus", "-rax", "-mon", ...) so a fixed ending can't serve as an entity cue. Split 2,000 for train and 1,000 for eval.
   - Person names: 70, split 46 / 24.
   - Train uses the train pools; valid, test and synthetic data use the eval pools, so no name is shared between training and evaluation.
   - **T0 keeps ProsQA's own 55 names** so that it stays verbatim, as the Coconut comparison requires. T0 therefore does not test name generalisation; T1 and above do.
2. **Distractor share.** The plan said about 30% extra sentences. As built it is 0.3 × the number of edges, which comes out at **23% of all sentences**. This is recorded here rather than changed.
3. **Negated distractors** ("No X is mistaken for a Y", "Some Xs are not Ys") are only placed between X and Y when there is no path X → Y, so they never contradict the graph. They also never mention the root or either option, so they can't hint at the answer. The non-negated distractors pick entities uniformly, independent of reachability.
4. **Typo rules**, from two bugs the tests caught:
   - A typo must not be within edit distance 1 of any *other* entity's name. First version: "Mia" → "Mua", which is a one-swap typo of "Uma", another person in the same example.
   - A typo must not be another surface form of the *same* entity. First version: "wairodors" → "wairodor", which is just the singular.
   - Both rules are now enforced in `typo()` and in `render()`.
5. **The question isn't noised** at T3, because the question form isn't what this stage tests. It is still drawn from the 3 question templates.

### 3. Data checks (`data_checks.json`)

**Round trip.** The generator's inverse (it knows every template, the fillers and the example's names, with typo tolerance) recovers exactly the gold edges, root and option order:

| | T0 | T1 | T1-held | T2 | T3 |
|---|---|---|---|---|---|
| Valid (300) | 0 failures | 0 | 0 | 0 | 0 |
| Train sample (3,000) | 0 | 0 | 0 | 0 | 0 |

Harder-grid cells at T2 (300 each; 6/23, 6/128, 14/32, 24/64, 48/128): 0 failures. So the text encodes exactly the gold graph, and every label is derivable from the text.

**Regex oracle (X3)** on valid. It parses only "Every X is a Y." and "Name is a Y.", then runs BFS:

| | T0 | T1 | T1-held | T2 | T3 | Synthetic T2 cells |
|---|---|---|---|---|---|---|
| Accuracy | **1.000** | 0.513 | 0.523 | 0.447 | 0.480 | 0.45–0.52 |
| Questions where exactly one option was reachable | 100% | 0% | 0% | 0% | 0% | 0% |

One of the 13 T1 templates coincides with T0's form. A proof of 3–6 hops therefore almost never consists only of T0-form sentences, so the regex parser never decides. **The paraphrased levels are not regex-solvable with the original templates.**

**Leakage probes.** These are surface features only: exact name matches, sentence order, and first or second position in a sentence, with no knowledge of templates. The **in-degree-tied** questions are the ones where the option in-degrees are equal, so ProsQA's known shortcut doesn't help there.

| Level | LR surface: all / tied | LR + root co-occurrence: all / tied | Mention-count rule: all / tied |
|---|---|---|---|
| **Fit on 80% of train, scored on the held-out 20% (1,206 tied)** | | | |
| T0 | 0.678 / **0.516** | 0.678 / **0.516** | 0.669 / **0.488** |
| T1 | 0.676 / **0.508** | 0.676 / **0.508** | 0.671 / **0.493** |
| T1-held | 0.669 / **0.488** | 0.669 / **0.488** | 0.673 / **0.499** |
| T2 | 0.633 / **0.485** | 0.638 / **0.479** | 0.639 / **0.493** |
| T3 | 0.634 / **0.498** | 0.633 / **0.494** | 0.636 / **0.502** |
| **Fit on train, scored on valid (98 tied)** | | | |
| T0 / T1 / T1-held / T2 / T3, tied | 0.49 / 0.46 / 0.48 / 0.55 / 0.49 | 0.49 / 0.46 / 0.48 / 0.58 / 0.45 | 0.45 / 0.49 / 0.60 / 0.56 / 0.48 |

- On the full sets the probes reach 0.63–0.68. That is ProsQA's in-degree shortcut seen through mention counts, as in Stage 1. Distractors at T2/T3 lower it to about 0.63, because they add mentions that have nothing to do with in-degree.
- **On the tied subset every probe is at chance at every level** (0.48–0.52 with 1,206 questions, CI ±0.03). The valid-only figures have 98 questions (CI ±0.10). Their spread (0.45–0.60) is consistent with chance, and the 1,206-question held-out set doesn't confirm any of the higher values.
- So the in-degree-tied subset remains the right subset for reporting, at every text level.

**Gate results:**

| Gate | Result |
|---|---|
| Oracle 1.000 on T0 | ✅ 1.000 |
| Leakage probes at chance on the tied subset | ✅ 0.48–0.52 (n = 1,206) |
| Round trip exact | ✅ 0 failures |

### 4. Timing (`timing_smoke.json`)

The stand-in encoder has hashed char-trigram embeddings (4,096 × 64), 2 transformer layers with d = 64, and 329k parameters, 262k of them embeddings. Batch 32, 4 CPU threads, forward + backward:

| Input | Sequence length | Per batch | Per epoch (17,886 questions) |
|---|---|---|---|
| T0, train | 318 | 0.16 s | 1.5 min |
| T2, train | 518 | 0.32 s | **3.0 min** |
| T2, sentence-local attention | 518 | 0.34 s | 3.2 min (no faster at this length) |
| 24 hops / 64 nodes, eval | 801 | 0.19 s | 1.8 s per 300-question cell |
| 48 hops / 128 nodes, eval | 1,625 | 0.63 s | 5.9 s per 300-question cell |

Long inputs are cheap enough that the stress cells **don't need the 96-node cap** the proposal allowed for.

**Re-estimated cost of one full text run:**
- encoder: about 3 min per epoch;
- LIMINAL processor with probe: about 9 min per epoch (Stage 4e);
- plus mention/slot assignment.

That is about 12–15 min per epoch, or **1.2–1.5 h for 6 epochs**.

**The parameter count needs a decision in 6A.** The 262k embedding table is shared by every processor, so the processors are still size-matched to each other as in Stage 5. The token transformers X1/X2 will be matched to the *whole* model, embeddings included.

### 5. Limitations

- All the text is still synthetic and template-based. T1-held tests generalisation to unseen templates within the same family, not to natural language.
- T0 keeps the original names, so it doesn't test name generalisation.
- The leakage probes test shallow surface cues. They don't rule out cues a deeper model could find; the model-level ablations in 6A–6C (proposal §6) cover that.
- The timing comes from a stand-in, not the real 6A model.

### 6. Next steps — Phase 6A (needs OK)

At 1.2–1.5 h per run, the proposal's full 6A grid (3 text levels × 3 supervision levels × 2 processors = 18 runs) would take about 25 h, against the estimated 6–10 h. **Proposed trimmed 6A, about 9–11 h:**
- **Main grid at T2 only** (the hardest level 6A targets): S0, S1 and S2 for P-L (LIMINAL) and P-Gs (soft GIN-max). That is 6 runs, seed 0.
- **T0 sanity check:** P-L at S0, 1 run, to show that the text pipeline reproduces the facts-based result.
- Entities are mapped by name identity, as planned for 6A. Edges are learned by the relation scorer.
- **LR sweep:** 3 learning rates × 2 processors on a 4k subset for 2 epochs, at S1. About 1 h.
- **Gate:** some supervision level reaches valid ≥ 0.95 at T2, with learned-edge F1 ≥ 0.95.

T1 and T3 would be evaluated on the T2-trained checkpoints, which is free, rather than trained separately.

**Updated ETA for Stage 6:**

| Phase | Compute |
|---|---|
| 6A | about 9–11 h |
| 6B | about 10–14 h |
| 6C | about 15–20 h |
| **Total** | **about 35–45 h**, similar to the original estimate |


## Phase 6A — Learned edges, entities by name identity (2026-11-15)

**Status:** Complete. **Gate passed by LIMINAL at every supervision level**, so the untrimmed grid was not run (the user's rule: run it only if the trimmed grid does not give what we want, read as "P-L misses the gate"). Seed 0, valid and synthetic cells only; **test was not touched**.

**Headline:**
- **LIMINAL learns the graph from paraphrased, distractor-laden text (T2) from the answer alone:** valid 1.000, tied subset 1.000, learned-edge F1 0.989. With the reach probe (S1) it recovers **every edge of every valid example exactly** (F1 1.000) and is **1.000 at T = H on every harder cell up to 48 hops / 128 nodes**. That is Stage 4e's depth extrapolation, now with a graph the model learned from text.
- **First result where LIMINAL beats the size-matched GIN baseline (one seed).** At S1, on the same learned-edge pipeline, soft GIN-max reaches 1.000 on valid but only 0.95 / 0.71 / 0.46 / 0.45 at T = H on 6 / 14 / 24 / 48 hops (0.95 / 0.88 / 0.87 / 0.78 at T = 2H). LIMINAL is 1.000 on all eight.
- **The gap is in the processor, not just the graph.** Fixing soft GIN-max's edge errors while keeping its neighbour support restores 6 and 14 hops (0.99, 0.97) but **not 24 or 48 hops (0.41, 0.44)**. LIMINAL is 1.000 either way.
- **Edge supervision (S2) hurts template generalisation** for both processors: unseen templates 0.55 (LIMINAL) and 0.68 (GIN), against 0.93–0.98 without edge labels.
- **Answer-only training is unstable at LR 0.003 for both processors.** Soft GIN-max at T2 and LIMINAL at T0 each collapsed to chance in epoch 1, while LIMINAL at T2 did not. Both collapsed runs keep their epoch-0 checkpoints. An earlier in-session reading that "LIMINAL is stable where GIN collapses" was wrong and is retracted.

### 1. What was built

| File | What |
|---|---|
| `src/data/prosqa_text_batch.py` | Rendered record → tensors. Mentions located by name identity (singular, plural, recorded T3 typos); every fact sentence has exactly 2 mentions (checked); two directed candidate pairs per sentence, labelled positive only for the "is a" sentence that asserts that edge (not a distractor naming the same pair). Query roles from name identity. Deterministic crc32 trigram hashing. |
| `src/models/text_model.py` | `TextReasoner`: hashed char-trigram embeddings (4,096 × 64) + capitalisation + in-sentence position → 2-layer transformer run **per sentence** (sentence order carries no information; tested). Relation scorer MLP on `[h_x, h_y, h_x*h_y]` → directed p(x is a y). Soft adjacency by noisy-or, `E[y, x] = 1 − Π(1 − p)` (receiver y hears from sender x). Slots = mean projected mention state + role embedding (root / option). Processor: LIMINAL `LatentWorkspace` (max aggregation, edge gating, tied) or soft GIN-max; then the usual root/option readout. `edge_source` switch: learned / gold / corrected / none. |
| `src/models/baselines.py` | `BaselineProcessor(soft_edges=True)`: GIN aggregates `max_j (E_ij · v_j)` over senders with E > 0. Equals hard GIN on binary E (tested). |
| `scripts/train_text.py` | Trainer: S0 / S1 / S2, random T 4–24 in training, T = 8 for valid, warmup + cosine, valid-only selection with the Stage 4 NLL tie-break. Refuses the test split. |
| `scripts/stage6_eval.py` | Valid at T1/T1held/T2/T3 (T0 runs: T0), ablations, harder T2 cells at T = H and 2H → `phase_a/stage6a_eval.json` |
| `scripts/stage6a_run.py` | Driver: sweep → trimmed grid → eval → gate → full grid if needed. Two jobs at a time. |
| `phase_a/gold_edge_grid.py` | Follow-up: S1 models on harder cells with gold / corrected / learned E → `gold_edge_grid.json` |
| `tests/test_text_model.py` | 14 tests: pair counts and labels at every level, trigram determinism, gold-adjacency direction, E only on co-mentioned pairs and = σ for single-sentence pairs, sentence-order invariance (both processors), edge-source switch, slot growth to 64, soft GIN = hard GIN on binary edges, trainer refuses test |

Full suite: 365 passed, 10 skipped.

**Parameters (both processors share everything but the processor):** embeddings 262,144; encoder 70,144; relation scorer 12,417; slots 4,352; readout + probe 20,739; **processor 38,466 (LIMINAL) vs 38,377 (soft GIN-max, width 296 as in Stage 5)**. Total ≈ 408k.

**Decisions and why:**
1. **Neighbour support = all co-mentioned pairs**, for both processors. E is exactly 0 for pairs that never share a sentence and in (0, 1) otherwise. Thresholding E would cut the gradient to false negatives; this way both processors see the same support and the same soft weights.
2. **Query roles given** by name identity in 6A (root = record root; options in the question's order). 6B must learn them.
3. **S2 has no coreference loss** because the mapping is given in 6A.
4. **Sweep: 3 epochs on 4k** (the 6.0 plan said 2), to match Stage 5's sweeps.
5. **LR chosen at S1 and used for all supervision levels.** This turned out to matter (§4).
6. **A pre-sweep smoke** (P-L, S2, 4k, `phase_a/smoke_learncheck_T2_PL_S2_4k.log`) reached valid 1.000 and edge F1 0.9999 after one epoch. It confirmed that the pipeline works before the grid; it is not part of the results. It used a first version of the pair labels that also marked distractors naming a gold pair as positive, fixed before the sweep.

### 2. LR sweep (T2, S1, 4k questions, 3 epochs)

| | LR 0.0003 | LR 0.001 | LR 0.003 |
|---|---|---|---|
| LIMINAL: valid / edge F1 | 0.993 / 0.71 | 1.000 / 0.81 | **1.000 / 0.97** |
| Soft GIN-max: valid / edge F1 | 0.963 / 0.66 | 1.000 / 1.00 | **1.000 / 1.00** |

Both tied at 1.000 for LR 0.001 and 0.003; the lower valid select loss picked **0.003 for both**.

### 3. Main grid (T2, 6 epochs, patience 3) and T0 check

| Run | Best epoch | Valid T2 | Tied (98) | Edge F1 | Exact graphs | Wall time |
|---|---|---|---|---|---|---|
| **P-L S0** | 4 | **1.000** | 1.000 | 0.989 | 45% | 97 min |
| P-Gs S0 | 0 (collapsed in ep. 1) | 0.987 | 0.980 | 0.954 | 1% | 32 min |
| **P-L S1** | 5 | **1.000** | 1.000 | **1.000** | **100%** | 98 min |
| P-Gs S1 | 4 | 1.000 | 1.000 | 0.979 | 19% | 52 min |
| P-L S2 | 0 (early stop) | 1.000 | 1.000 | 1.000 | 100% | 62 min |
| P-Gs S2 | 4 | 1.000 | 1.000 | 1.000 | 100% | 49 min |
| P-L S0, **T0** | 0 (collapsed in ep. 1) | T0: 1.000 | 1.000 | 1.000 | 100% | 38 min |

The gate is "valid ≥ 0.95 at T2 with edge F1 ≥ 0.95": all six T2 runs pass, LIMINAL at every level. Total 6A wall time ≈ 5 h (two jobs in parallel), below the 9–11 h estimate.

**Ablations (valid, training level):**

| Run | Gold E | No edges | Rewired pairs | Options swapped |
|---|---|---|---|---|
| P-L S0 / S1 / S2 | 1.000 / 1.000 / 1.000 | 0.54 / 0.43 / 0.55 | 0.54 / 0.54 / 0.52 | 0.000 / 0.000 / 0.000 |
| P-Gs S0 / S1 / S2 | 0.993 / 1.000 / 1.000 | 0.54 / 0.46 / 0.45 | 0.59 / 0.56 / 0.44 | 0.023 / 0.000 / 0.000 |
| P-L S0, T0 | 1.000 | 0.55 | 0.49 | 0.000 |

All as expected: no edges and rewired ≈ 0.5, swapped ≈ 0. **The answer depends on the learned graph.**

**Text levels (valid; T2-trained models evaluated on the others, no retraining):**

| Run | T1 | T1-held | T2 | T3 |
|---|---|---|---|---|
| P-L S0 | 1.000 | **0.977** | 1.000 | 0.960 |
| P-Gs S0 | 0.997 | 0.870 | 0.987 | 0.910 |
| P-L S1 | 1.000 | 0.927 | 1.000 | **0.963** |
| P-Gs S1 | 1.000 | 0.927 | 1.000 | 0.943 |
| P-L S2 | 1.000 | 0.547 | 1.000 | 0.813 |
| P-Gs S2 | 1.000 | 0.677 | 1.000 | 0.867 |

Learned-edge F1 on T1-held is 0.44–0.80 for every run, and none gets an exact graph there. So unseen templates are partly misparsed, and the reasoner absorbs some of it.

**Harder grid, rendered at T2 (300 questions per cell, Stage 4 generator seed):**

| Run | 6/23 H / 2H | 14/32 H / 2H | 24/64 H / 2H | 48/128 H / 2H |
|---|---|---|---|---|
| P-L S0 | 0.38 / 0.95 | 0.33 / 0.68 | 0.42 / 0.59 | 0.52 / 0.53 |
| P-Gs S0 | 0.51 / 0.82 | 0.42 / 0.54 | 0.47 / 0.44 | 0.49 / 0.48 |
| **P-L S1** | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** |
| P-Gs S1 | 0.95 / 0.95 | 0.71 / 0.88 | 0.46 / 0.87 | 0.45 / 0.78 |
| P-L S2 | 1.000 / 1.000 | 1.000 / 1.000 | 0.99 / 1.000 | 0.77 / 1.000 |
| P-Gs S2 | 1.000 / 1.000 | 0.88 / 1.000 | 0.82 / 1.000 | 0.70 / 1.000 |
| P-L S0, T0 | 0.53 / 0.54 | 0.52 / 0.52 | 0.51 / 0.50 | 0.47 / 0.48 |

The T0 model is at chance on the T2-rendered cells. That is expected: they use templates, distractors and names it never saw, so this is not a depth result. Learned-edge F1 on the cells matches valid: about 0.986 for P-L S0, 1.000 for P-L S1, about 0.975 for P-Gs S1, and 1.000 for S2.

**Graph vs processor (`phase_a/gold_edge_grid.json`, S1 models, T = H):**

| Cell | P-Gs learned | P-Gs corrected | P-Gs gold | P-L learned | P-L corrected | P-L gold |
|---|---|---|---|---|---|---|
| 6/23 | 0.950 | **0.993** | 0.947 | 1.000 | 1.000 | 1.000 |
| 14/32 | 0.713 | **0.967** | 0.807 | 1.000 | 1.000 | 0.927 |
| 24/64 | 0.463 | 0.410 | 0.447 | 1.000 | 1.000 | 0.677 |
| 48/128 | 0.447 | 0.440 | 0.467 | 1.000 | 1.000 | 0.530 |

- **Corrected** keeps the learned E's support and magnitudes but moves gold edges to ≥ 0.99 and other co-mentioned pairs to ≤ 0.01.
- **Gold** replaces E with the binary adjacency. That also removes every non-edge neighbour, a support the processors never saw in training, so it hurts both. It is not a clean parser-vs-reasoner test on deep cells; on valid (≤ 6 hops) gold E gives 1.000 for every run.

### 4. What the results show

1. **6A's question is answered: given the entities, LIMINAL learns the graph from text.** It does so from the answer alone (S0: F1 0.989) and exactly with the reach probe (S1). The answer depends on that graph (ablations).
2. **Depth extrapolation survives learning the graph, for LIMINAL at S1:** 1.000 at T = H to 48 hops / 128 nodes, from training on 3–6 hops. That is the Stage 4e property reproduced from text.
3. **LIMINAL vs soft GIN-max on learned edges, S1 (one seed):** both are 1.000 in distribution. On the harder cells LIMINAL is exact and soft GIN-max falls to near chance at T = H from 24 hops on (0.78–0.87 at T = 2H).
   - The corrected-E test shows that GIN's **graph errors explain the 6–14-hop losses but not the deep ones**. With a corrected graph GIN is still at chance on 24 and 48 hops at T = H.
   - Stage 5 found the opposite with hard, given edges: there GIN-max + probe equalled 4e for T ≥ 2H and was exact at T = H on 2/3 seeds.
   - The difference: here each node also has many near-zero-weight neighbours (every co-mentioned pair). LIMINAL's message passing (message MLP on [v_i, v_j, e_ij], gate a·E/(1+E), GRU update) stays a clean one-hop-per-step reachability operator under that support. The tied GIN layer (`LN(v + MLP((1+ε)v + max_j E_ij v_j))`) does not, beyond its training depth.
   - So the proposal's §8 prediction "P-L ≈ P-Gs on learned E" is **false on this seed**, and the alternative, "**LIMINAL adds something once the graph is learned**", is supported. The pre-registered criterion needs 3 seeds and P-Gh as well (6C). Until then this is a **single-seed result, not a claim**.
4. **S0 doesn't extrapolate in depth for either processor.** That is the same pattern as Stage 4d → 4e: without the per-step probe, the step rate isn't pinned to one hop.
5. **Edge supervision (S2) trades template generalisation for nothing.** In distribution it matches S1. At T = H on 48 hops it is worse (0.77 / 0.70), and on unseen templates it is much worse (0.55 / 0.68). Labelling edges seems to make the relation scorer memorise the 13 training templates. **S1 is the best supervision level for LIMINAL.**
6. **Answer-only (S0) training at LR 0.003 can collapse to a dead graph**: every p < 0.5, E ≈ 0, chance, unrecoverable. This happened in 2 of 3 S0 runs (P-Gs T2, P-L T0) and in 0 of 4 S1/S2 runs, right after warmup reaches peak LR. Both collapsed runs still selected an epoch-0 checkpoint that passed. Cause (likely): an LR chosen at S1 and applied to S0. **Not a LIMINAL-vs-GIN difference.**

**Pre-registered predictions (proposal §8), as far as 6A can test them:**

| Prediction | 6A result |
|---|---|
| T0 is easy at S0 (≥ 0.99) | ✅ 1.000 (one P-L run, which collapsed after epoch 0) |
| S0 works at T1 but drops at T2 | ❌ S0 is 1.000 at T2 for LIMINAL (0.987 GIN). Answer-only learning was stronger than expected. |
| P-L ≈ P-Gs on learned E, both > P-Gh | ❌ for P-L ≈ P-Gs: P-L > P-Gs on harder cells at S0 and S1 (1 seed). P-Gh not run yet. |
| Depth extrapolation survives when edge F1 ≥ 0.99 | ✅ for P-L S1 (F1 1.000, exact to 48 hops). For P-Gs it fails even with corrected edges. |
| T1-held within 0.05 of T1 | ✅ P-L S0 (−0.023); ❌ P-L S1 (−0.073), P-Gs S0/S1 (−0.13 / −0.07), both S2 (−0.45 / −0.32) |

### 5. Limitations

- **One seed.** All LIMINAL-vs-GIN statements need 6C's 3 seeds and P-Gh.
- **Entities and query roles are given** (name identity). 6B removes that.
- **Valid's tied subset is 98 questions** (CI about ±0.10). The harder cells are 300 questions each (CI about ±0.05 near 0.5).
- **The deep cells are evaluated at T2 only.** T1-held and T3 deep cells were not run.
- **One LR (0.003) for all levels.** S0 needs its own sweep or a lower LR.
- **Selection rule:** P-L S2 stopped at epoch 0 (no later epoch beat the tie-break), so its scorer is the least trained. That may inflate its template-generalisation loss.
- **Soft GIN-max's training depth** was T 4–24, the same as LIMINAL's. Its deep failure might be partly a training-depth effect; see next steps.
- **Still synthetic, template-based text.**

### 6. Next steps

- **6B (needs OK): learn the entities too.**
  - Slot attention with a coreference bias, as in proposal §3, and learned query roles.
  - Same T2 data, plus T1-held and T3 deep cells.
  - Recommended scope: **S1 and S0 for P-L and P-Gs**. S2 is optional, given §4.5.
  - Add an **S0 LR sweep** (or LR 0.001) to address the collapse.
  - Rough cost 10–14 h.
- **Then 6C:** 3 seeds of the best level for P-L, P-Gs, P-Gh, X1, X2; test once per final run; full grid. This decides the "LIMINAL adds something" criterion.
- **A cheap control worth adding to 6B or 6C:** soft GIN-max trained with T up to 48, to see whether its depth failure under soft support is a training-depth effect rather than an architectural one. That guards against over-reading the S1 gap.

## Phase 6B — Learned entities, edges and query roles (2026-11-15)

**Status:** Complete (approved by the user: "Yes, start 6B"; trimmed by the user, §4). Runs in `phase_b/`. Seed 0, valid and synthetic cells only; **test was not touched**.

**Headline:**
- **Gate passed by both processors (S1):** with no entity mapping and no query roles given, LIMINAL reaches valid 0.997 at T2 (edge F1 0.94) and soft GIN-max 1.000 (edge F1 0.995).
- **The 6A depth gap did not survive learned entities:** past 6 hops both are at chance at T = H. LIMINAL is ahead on no deep cell.
- **Answer-only (S0) finds only the in-degree shortcut** for both (4k sweep).
- **Under the user's decision rule (§4), Stage 6 closes: LIMINAL ties an aligned GNN, from text as well. 6C is not run.**

**What changes from 6A:** no mention → entity mapping and no query roles are given. The model sees only tokens (char-trigrams, capitalisation, in-sentence position) and which sentence is the question. It has to find the entities (coreference over plurals, typos and case), the "is a" edges and the root / option roles itself. Gold entities, mentions and edges are used only as labels (S1 probe, metrics, ablations).

### 1. What was built

| File | What |
|---|---|
| `src/data/prosqa_text_batch6b.py` | `collate_6b`: token-level batch. Relation candidates are **every ordered pair of distinct tokens** in each fact sentence (no mention list). `tok_type` (id per lower-cased string) is used only to deduplicate the slot seeding: identity vectors are already a function of the lower-cased trigrams, so this is a speed-up, not information. Gold mentions / entities / edges are labels only. |
| `src/models/text_model_6b.py` | `EntityTextReasoner` (below). |
| `src/models/message_passing.py` | **Opt-in sparse message path** (`sparse_messages`, off by default). With edge gating, messages from non-neighbours are zeroed or masked anyway, so evaluating the message MLP only on neighbour pairs is the same function; tested against the dense path for values and gradients (`tests/test_message_passing_sparse.py`). Enabled only inside the 6B model. Earlier stages and the frozen model run the dense path, unchanged. About 3× faster at 6B's ~70 slots (graph density ≈ 18%). |
| `scripts/train_text.py` | `--entities learned` selects the 6B model; `--mentions`, `--roles`, `--theta`, `--tau`, `--max-slots`, `--mention-l1`. Valid metrics add mention F1, coreference pair F1, exact binding, role-pointer accuracy (also up to the best relabelling) and slots per example. |
| `scripts/stage6b_eval.py` | Valid at T1/T1held/T2/T3; ablations gold / corrected E (placed on the learned slots), no edges, rewired relation scores, options swapped (relabel-aware); harder cells at T2 (T = H, 2H) plus 14/32 and 48/128 at T1held and T3 (T = H). Slot cap raised to 256 at eval. |
| `scripts/stage6b_run.py` | Driver: LR sweep (S1 and S0, both processors) → T2 grid + GIN depth control → eval → gate. |
| `tests/test_text_model_6b.py`, `tests/test_message_passing_sparse.py` | 11 + 5 tests: token-pair counts and labels, identity vector case/context invariance, masks and gradient flow, sentence-order invariance (both processors), gold edge source on slots, options-swap flag, slot growth with the cap, trainer save/reload; sparse = dense. Full suite: 381 passed, 10 skipped. |

**The model as run (`--mentions none --roles learned`):**
- **Identity vector** z_t = normalize(W_z · trigram-embedding(t)), context-free, W_z initialised to the identity. Every occurrence of a lower-cased string has the same z; plural, typo and different-name similarity comes from shared trigrams and is reshaped by training.
- **Slots: seeded slot attention.** Greedy seeds over the example's tokens (a token starts a slot unless cos(z, seed) > θ = 0.6), then 2 rounds of soft assignment A[t, k] = softmax_k([z·c_k, θ] / τ), τ = 0.1, the last column meaning "no slot", with prototype update c_k = normalize(Σ A z). Entries below 0.01 are zeroed, so slot pairs that never share a sentence get E exactly 0, as in 6A. Every identity cluster gets a slot: about 65–70 per example at T2 (≈ 23 entities, the rest function words and punctuation), cap 96 in training and 256 at eval.
- **Edges:** relation MLP on [h_t, h_t', h_t*h_t'] over token pairs, lifted to slots by noisy-or through A: E[y, x] = 1 − exp(Σ A[t, x] A[t', y] log(1 − R[t, t'])), diagonal 0.
- **Roles:** 3 logits per question token, softmax over the question's tokens, lifted to slots through A. **Role-distinctness prior:** option 0's pointer is softly excluded from the root's slot, and option 1's from both (the question always names three distinct entities). Role names are arbitrary to the model, so role accuracy is reported **up to the best fixed relabelling** over the eval set.
- **Processor and readout** as 6A (LIMINAL `LatentWorkspace` or soft GIN-max, width 296); readout reads [root, opt0, opt1, root−opt0, root−opt1] through the soft pointers.
- **S1 probe** on gold *mention tokens*, read through A (proposal §4). Labels from the gold graph: process supervision.

**Parameters:** total ≈ 408k. Processor 38,466 (LIMINAL) vs 38,377 (soft GIN-max).

### 2. Smokes and design decisions (4k questions, LIMINAL, LR 0.001)

The first designs failed in ways worth recording. The aborted runs are kept in `phase_b/aborted_smokes/`.

| Smoke | Design | What happened | Change |
|---|---|---|---|
| 1 | Learned mention score μ gates A; seeds = tokens with μ > 0.5 (cap 48); L1 0.01 on μ | S0 and S1: the L1 term drove every μ below 0.5 within one epoch → **no slots**, chance, no gradient path back (K = 0) | Rank-based seeding, L1 0.001 |
| 2 | Rank-based seeds (top μ up to 48) | S0: μ → 0.001, every assignment under the floor, graph empty. S1: entities bound (coreference 0.996) but **all three role pointers collapsed onto the person** (role logits include log μ, and the person had the highest μ); with root = option 0 = option 1, the decoder sees no difference between options. Also, μ·μ′ shrinks every lifted edge. | Drop the mention score: every identity cluster is a slot |
| 3 | No μ; every cluster a slot (cap 96) | Binding 0.88–0.91 from the identity vectors alone. Role pointers still collapsed onto one slot (S1: the root's), so options were never distinguishable | Role-distinctness prior |
| 4 | + role-distinctness prior | **S1 learns:** valid 0.83 at epoch 2 and rising, tied 0.81, roles 1.000 up to relabelling (pointer "root" holds option A, "option 1" holds the person), binding 0.95, coreference 0.998; edges soft (precision 0.50, recall 0.19 at E > 0.5); gold E 0.97, no edges 0.45, options swapped 0.18. **S0 stays at chance** (no edges, pointers wrong). | Final design |
| 4b | S0, **query roles given** (intermediate rung) | 0.70 after 3 epochs, but tied 0.53 and edge F1 0: the in-degree shortcut, not a graph | Used as S0's fallback rung |

**Decisions and why:**
1. **No mention detection.** Every candidate learned mention gate collapsed. Giving every identity cluster a slot costs compute (about 70 slots instead of 23) but leaves nothing to collapse; function-word slots just have to get no edges. The sparse message path pays for the extra slots.
2. **Seeded rather than random-init slot attention** (deviation from proposal §3). A merged pair of entities breaks reachability; seeding from the identity vectors binds about 90% of examples exactly at initialisation.
3. **Role-distinctness prior.** It encodes only the question format (three distinct entities) and nothing about which tokens they are.
4. **S0 fallback rung.** If a processor's S0 sweep never beats 0.6, its S0 grid run is "learned entities and edges, **roles given**" at LR 0.001. That rung is weaker than the 6B claim and is reported separately; it cannot pass the gate.
5. **LR sweep for S0 and S1 separately**, both processors: 6A chose the LR at S1, and S0 then collapsed at it.
6. **GIN training-depth control** (6A next steps): soft GIN-max, S1, random T 4–48 instead of 4–24.
7. **Gate (proposal §7):** some model reaches valid ≥ 0.95 at T2 with no given mapping.

**Run-to-run variance (noted during the sweep):** `sweep_PL_S1_lr0.001` has the same model, seed, data and LR as smoke 4 S1 but stayed at chance for 3 epochs (0.55 / 0.55 / 0.46), while smoke 4 reached 0.83. The code differs only in metrics; CPU threading is not bit-deterministic. On 4k questions, whether the role pointers break symmetry in time is therefore partly luck, and the 3-epoch sweep is a noisy LR selector for this model.

### 3. LR sweep (T2, 4k questions, 3 epochs; best valid over epochs)

| | LR 0.0003 | LR 0.001 | LR 0.003 | Pick |
|---|---|---|---|---|
| LIMINAL S1 | 0.570 | 0.553 | **0.933** (tied 0.90, edge F1 0.85) | 0.003 |
| Soft GIN-max S1 | 0.963 | **1.000** (edge F1 0.996 from epoch 1) | 1.000 | 0.001 |
| LIMINAL S0 | 0.447 | 0.627 (tied 0.56, edge F1 0) | 0.447 | 0.001 |
| Soft GIN-max S0 | 0.650 (tied 0.52) | 0.693 (tied 0.54, edge F1 0) | 0.553 | 0.001 |

- **With learned entities, soft GIN-max learns the parse faster and at every LR**; LIMINAL learns only at the highest LR within 3 epochs on 4k questions. In-distribution learning speed is in GIN's favour.
- **S0 is the in-degree shortcut for both processors** (tied ≈ 0.5, no edges). Both S0 sweeps cleared the driver's 0.6 floor, so their grid runs use learned roles (not the given-roles fallback). The floor was meant to detect "did not learn" and a shortcut passes it; the full-data runs, the tied subset and the ablations decide whether S0 learns a graph.

### 4. Trim and decision rule (user, 2026-11-16)

- **The two answer-only (S0) full runs were cut.** The sweep (§3) showed S0 finds only the in-degree shortcut for both processors; a full run confirming it changes no decision. The driver was stopped while the two S1 runs trained (they were not restarted); `scripts/stage6b_finish.py` waits for them, trains the GIN depth control (P-Gs, S1, random T 4–48) and runs the evaluation.
- **Decision rule for what follows 6B (agreed with the user before the deep-cell results were seen):**
  - **6C (3 seeds) is run only if the depth gap holds**: on the harder cells, LIMINAL S1 with learned entities stays ahead of soft GIN-max S1, as in 6A.
  - **If it does not hold, Stage 6 closes** as "LIMINAL ties an aligned GNN, from text as well", and the effort moves to a task that needs the external workspace.

### 5. Results (T2, S1, seed 0, valid and synthetic cells; `phase_b/stage6b_eval.json`)

| Run | LR | Best epoch | Valid T2 | Tied (98) | Edge F1 | Exact graphs | Coreference F1 | Exact binding | Roles* | Wall time |
|---|---|---|---|---|---|---|---|---|---|---|
| **P-L S1** (LIMINAL) | 0.003 | 0 (early stop at 3) | **0.997** | 0.990 | 0.938 | 2% | 0.995 | 88% | 0.997 | 3.0 h |
| P-Gs S1 (soft GIN-max) | 0.001 | 3 | **1.000** | 1.000 | 0.995 | 93% | 0.997 | 94% | 1.000 | 3.0 h |

\*Up to the best fixed relabelling of the three role pointers.

**Gate (valid ≥ 0.95 at T2 with no given mapping): passed by both.** LIMINAL learns entities, edges and query roles from raw tokens, with the reach probe as the only extra supervision.

**LIMINAL's later epochs:** valid 0.983 / 0.993 / 0.997 at epochs 1–3, never better than epoch 0 on the selection loss. From epoch 1 its edges sit below the 0.5 threshold (edge F1 ≈ 0.01 while it still answers) and entities merge (slots per example 61 → 48, exact binding 88% → 57–68%).

**Ablations (valid T2):**

| Run | Gold E | Corrected E | No edges | Rewired | Options swapped |
|---|---|---|---|---|---|
| P-L S1 | 0.993 | 0.997 | 0.55 | 0.53 | 0.007 |
| P-Gs S1 | 1.000 | 1.000 | 0.55 | 0.52 | 0.000 |

As expected: the answer depends on the learned graph.

**Text levels (valid, no retraining):**

| Run | T1 | T1-held | T2 | T3 |
|---|---|---|---|---|
| P-L S1 | 0.990 | 0.623 (tied 0.57) | 0.997 | 0.927 |
| P-Gs S1 | 1.000 | 0.550 (tied 0.42) | 1.000 | 0.953 |

Unseen templates fail for both (6A, entities given: 0.93 for both). Learned-edge F1 on T1-held is 0.44 for both. On T3 only 9% of examples keep every entity in its own slot (typos split or merge clusters), yet accuracy stays above 0.92.

**Harder grid (300 per cell; accuracy, with edge F1 / exact binding in brackets):**

| Cell | P-L T = H | P-L T = 2H | P-Gs T = H | P-Gs T = 2H |
|---|---|---|---|---|
| T2 6/23 | 0.980 (0.96 / 75%) | 0.977 | 0.990 (0.99 / 82%) | 0.997 |
| T2 14/32 | **0.520** (0.96 / 71%) | 0.617 | **0.430** (0.99 / 85%) | 0.867 |
| T2 24/64 | 0.520 (0.94 / 25%) | 0.530 | 0.520 (0.98 / 50%) | 0.537 |
| T2 48/128 | 0.500 (0.87 / 0%) | 0.500 | 0.537 (0.94 / 5%) | 0.473 |
| T1-held 14/32 | 0.483 | – | 0.487 | – |
| T3 14/32 | 0.443 | – | 0.487 | – |
| T1-held 48/128 | 0.503 | – | 0.547 | – |
| T3 48/128 | 0.447 | – | 0.577 | – |

In 6A (entities given) P-L S1 was 1.000 on all four T2 cells at T = H and 2H, and P-Gs S1 was 0.95 / 0.71 / 0.46 / 0.45 at T = H.

### 6. What the results show

1. **The 6B question is answered: yes, in distribution.** Both processors learn the entities, the graph and the query roles from text with no given mapping (S1), and answer from that graph.
2. **The 6A depth gap did not survive learned entities.** Past 6 hops both models are at chance at T = H. LIMINAL is not ahead on any deep cell; at 14 hops and T = 2H soft GIN-max is ahead (0.867 vs 0.617). **By the decision rule in §4, 6C is not run and Stage 6 closes: LIMINAL ties an aligned GNN, from text as well.**
3. **Why depth fails here (not separated by an experiment):**
   - The entity front end degrades with size: exact binding falls to 25–50% at 64 nodes and 0–5% at 128. One merged or split entity breaks a long chain, for either processor.
   - LIMINAL's graph is not exact even where binding holds (22% exact graphs at 14/32, against 86% for GIN), and its selected checkpoint had one epoch of training.
   - GIN's 14/32 cell has 86% exact graphs but 0.43 at T = H and 0.87 at T = 2H: its step rate is not one hop per step, as in 6A.
   - The GIN depth control (§8) shows the training T range is a further cause: with random T 4–48, GIN reaches 0.97 (14 hops) and 0.89 (24 hops) at T = 2H.
4. **In-distribution learning is in GIN's favour:** faster, at every LR, with a near-exact graph. LIMINAL needed the highest LR, and its graph drifted after epoch 0.
5. **Answer-only (S0) does not learn the graph once entities and roles are learned too** (sweep): both processors find the in-degree shortcut.
6. **Template generalisation is worse than in 6A for both** (0.55–0.62 vs 0.93). A possible cause, not tested: scoring every token pair gives the relation scorer more ways to memorise the training templates.

### 7. Limitations

- **One seed**, valid (300) and synthetic cells (300 each); test untouched.
- **The S0 full runs were cut** (§4); S0 evidence is from the 4k sweep only.
- **No parser-vs-processor split on the deep cells** (corrected E was run on valid only), so the depth failure is not attributed.
- **LIMINAL's LR (0.003) came from a noisy 3-epoch sweep** in which two lower LRs did not learn in time; a longer warm-up or a lower LR on full data might give a cleaner graph. Not tried.
- **The entity front end (seeded slots, θ 0.6) was fixed**, not tuned, and no mention detection was learned (every identity cluster is a slot).
- **The GIN depth control (random T 4–48, §8) has no LIMINAL counterpart.** LIMINAL was trained only with random T 4–24, so the control shows what a wider T range does for soft GIN-max, not that LIMINAL could not do the same.

### 8. GIN depth control (soft GIN-max, S1, random T 4–48; added when it finished)

Run `phase_b/T2_PGs_S1_T48_20261116T033025Z`: LR 0.001, best epoch 1, 2.9 h. Same evaluation as §5.

**In distribution (valid):** T2 1.000 (tied 1.000, edge F1 0.997, 95% exact graphs, binding 96%); T1 1.000; T1-held 0.553; T3 0.887. Ablations: gold E 1.000, corrected E 1.000, no edges 0.55, rewired 0.51, options swapped 0.000.

**Harder grid (T2), against the two §5 runs (random T 4–24):**

| Cell | P-L T = H | P-L T = 2H | P-Gs T = H | P-Gs T = 2H | **P-Gs T48** T = H | **P-Gs T48** T = 2H | T48 exact graphs / binding |
|---|---|---|---|---|---|---|---|
| 6/23 | 0.980 | 0.977 | 0.990 | 0.997 | 0.997 | 0.997 | 93% / 85% |
| 14/32 | 0.520 | 0.617 | 0.430 | 0.867 | 0.427 | **0.973** | 83% / 83% |
| 24/64 | 0.520 | 0.530 | 0.520 | 0.537 | 0.577 | **0.887** | 51% / 54% |
| 48/128 | 0.500 | 0.500 | 0.537 | 0.473 | 0.597 | 0.550 | 6% / 7% |

T1-held and T3 deep cells at T = H: 0.45–0.56 (chance).

**What it adds:**
1. **Training on a wider T range moves soft GIN-max's depth limit at T = 2H:** 14 hops 0.87 → 0.97, 24 hops 0.54 → 0.89. So part of the §5 depth failure was the T range seen in training, not only the entity front end.
2. **T = H is still at chance past 6 hops.** With learned entities, soft GIN-max needs about two steps per hop. LIMINAL's 6A property (exact at T = H) is the thing that was lost in 6B.
3. **Inexact binding is not always fatal:** at 24/64 only 54% of examples bind every entity exactly, but accuracy is 0.89 at T = 2H.
4. **48 hops / 128 nodes stays at chance** (binding 7%, and T = 96 is twice the trained maximum).
5. **Effect on the decision: none, and it leans further from LIMINAL.** On the deep cells the best 6B numbers are now GIN's. The comparison is not matched (no LIMINAL run with random T 4–48, and LIMINAL's selected checkpoint is epoch 0), so this is "LIMINAL is not ahead", not a measured GIN win at equal training.

**Bookkeeping note:** `driver_state.json`'s gate entry for `T2_PGs_S1` first held the control's edge F1 (0.997), because `run_dir("T2_PGs_S1")` also matched the `T2_PGs_S1_T48_*` folder. The entry is corrected to 0.995 and the glob fixed (`scripts/stage6b_run.py`). `stage6b_eval.json` is keyed by folder name and was not affected; every number in §5 comes from it.

### 9. Next steps

- **Stage 6 closes** under the user's rule. No 6C.
- **Next (needs the user's OK and a design):** a task that needs the external workspace, with its own go/no-go test and ablations showing each LIMINAL component earns its place (Stage 7).


---

# Stage 6C (diagnosis only, 2026-11-18): where does the 6B depth failure come from?

User reopened the question after Stage 6 was closed. No new training yet; two eval-only diagnostics on the 6B runs (seed 0, synthetic T2 cells, 300 each). Runs in `phase_c/` (`scripts/stage6c_diag.py`, `scripts/stage6c_theta.py`).

## 6C.1 Learned vs corrected vs gold edges on the deep cells (accuracy)

| Run, cell | T | learned | corrected | gold |
|---|---|---|---|---|
| P-L S1, 14 hops / 32 nodes | H | 0.52 | 0.75 | 0.95 |
| P-L S1, 24 / 64 | H | 0.52 | 0.49 | 0.80 |
| P-L S1, 48 / 128 | H | 0.50 | 0.53 | 0.57 |
| P-Gs S1, 14 / 32 | H / 2H | 0.43 / 0.87 | 0.46 / 0.86 | 0.44 / 0.75 |
| P-Gs T48, 14 / 32 | H / 2H | 0.43 / 0.97 | 0.47 / 0.98 | 0.47 / 0.57 |
| P-Gs T48, 24 / 64 | H / 2H | 0.58 / 0.89 | 0.56 / 0.92 | 0.55 / 0.57 |

Reading: **for LIMINAL the 6A property (exact at T = H) is still there once the edges are right** (gold 0.95 at 14 hops); the parser, mostly entity binding (exact binding 71% / 25% / 0% on the three cells), limits depth. Gold edges do not help soft GIN-max at T = H (its step rate is about two per hop), and its T = 2H accuracy even falls with gold edges (it adapted to soft learned weights). Overshoot hurts LIMINAL here too (14 hops, gold: 0.95 at T = 14, 0.72 at T = 28), unlike the paged runs of 7E.

## 6C.2 Clustering threshold theta (P-L S1, eval only, T = H)

| theta | valid acc | 14/32 acc (binding, edge F1) | 24/64 acc (binding, edge F1) |
|---|---|---|---|
| 0.6 (trained) | 0.997 | 0.52 (71%, 0.96) | 0.52 (25%, 0.94) |
| 0.8 | 1.000 | 0.47 (54%, 0.90) | 0.50 (24%, 0.88) |
| 0.9 | 0.993 | 0.47 (0%, 0.09) | 0.46 (0%, 0.06) |
| 0.95 | 0.993 | 0.49 (0%, 0.00) | 0.42 (0%, 0.00) |

**Raising theta does not help; binding gets worse** (names split). Merged distinct names are therefore not the whole story, and a threshold change is not the fix. The valid accuracy stays at 0.99 with edge F1 near 0 at theta >= 0.9, so valid accuracy alone does not show the graph is used (as in 6B's note on the in-degree shortcut). Diagnostic only: theta was not selected on these cells.

## Not done
No retrained front end, no LIMINAL run with random T 4-48 or lower LR (the 6B limitations), no second seed. Stage 6 stays closed in the README until a retrained run exists.

## Stage 6C.3 (full runs, 2026-11-18): hard-edge training did not fix depth

Setup (`phase_c/run_6c.sh`): 6B front end (entities, edges, roles learned), T2, S1, seed 0, θ = 0.7 (from the binding analysis), random T 4–48, soft edges in epoch 0 then straight-through hard edges (`--edge-mode st --st-after 1`), 4 epochs, patience 2. C6_L = LIMINAL (lr 0.003), C6_G = soft GIN-max (lr 0.001). Valid and synthetic cells only; test not touched. Logs: `phase_c/C6_L.log`, `C6_G.log`, `c6_eval.json`.

| | epoch 0 (soft) valid | epoch 1 (ST) valid | epoch 2 (ST) valid | selected |
|---|---|---|---|---|
| LIMINAL | 1.000 (edge F1 0.964) | 0.633 (F1 0.12) | 0.727 (F1 0.00) | epoch 0 |
| GIN-max | 1.000 (edge F1 0.999) | 0.970 (F1 0.96) | 0.967 (F1 0.93) | epoch 0 |

Both runs early-stopped at epoch 2. **Selection on valid picked the epoch-0 checkpoint for both, i.e. a soft-edge model; the straight-through phase never produced a better model.** For LIMINAL the switch to hard edges destroyed the learned graph (edge F1 to 0). So the final evaluation does not test the ST idea; it tests θ = 0.7 with T 4–48 training and soft edges.

Evaluation (`phase_c/c6_eval.json`, T = H unless stated; chance 0.5):

| cell | LIMINAL | GIN-max |
|---|---|---|
| T2 valid-like | 1.000 | 1.000 |
| 6 hops/23 nodes, T = H | 0.940 | 0.737 |
| 6 hops/23 nodes, T = 2H | 0.913 | 0.997 |
| 14 hops/32, T = H / 2H | 0.507 / 0.580 | 0.523 / 0.580 |
| 24 hops/64, T = H / 2H | 0.457 / 0.517 | 0.477 / 0.477 |
| 48 hops/128, T = H / 2H | 0.473 / 0.517 | 0.540 / 0.597 |

Result: **6C failed.** Past 6 hops both models are at chance, as in 6B. Neither θ = 0.7, the longer T range, nor ST training changed that. One seed, so this is a negative result for this recipe, not for the idea.

What this shows, combined with 6C.1/6C.2: the diagnosis (binding merges plus leaked soft edges create false paths) is consistent, but the one fix we tried (hard edges via ST) is unstable for LIMINAL when started after soft training, and from the start it collapses (smoke B). Untried: an annealed edge temperature, a hard-edge phase from a pretrained parser, a separately trained front end with frozen edges. Soft-only θ = 0.7 with T 4–48 (the arm that would attribute any ST effect) was not run; since the selected checkpoint is soft, the epoch-0 result is effectively that arm.

Stage 6 stays closed under the user's rule; this is recorded as diagnosis and a negative 6C attempt.
