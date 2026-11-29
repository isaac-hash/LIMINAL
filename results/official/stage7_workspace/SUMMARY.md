# Stage 7 — Paged reachability: summary

Proposal: [PROPOSAL.md](PROPOSAL.md). Phases 7.0 and 7A were approved by the user ("Yes, start 7.0 + 7A", 2026-11-16). **7B, 7C and 7D have not been started and need a separate OK.**

## Headline (7.0 + 7A, seed 0, valid and generated cells only)

- **7.0 passed:** the generator, oracles and leakage probes behave as designed (§1).
- **7A gate passed: the workspace couples on leak-free data.** With a scripted write policy (every slot of a page is written) and exact key lookup, LIMINAL answers every cross-page question exactly (valid 1.000; 1.000 at 8, 16 and 32 pages after training on 2–4). Removing, emptying, swapping or re-filing the store drops it to chance, and the memoryless model is at chance (0.49–0.51) on cross-page questions (§3).
- **Two predictions in the proposal were wrong, both in the direction of "easier":** answer-only training (W0) works as well as W1, and GIN-max inside the same system ties LIMINAL on every cell but one (§4).
- **What 7A does not show:** nothing here exercises the activity gate, halting or persistence, and the store is unbounded (up to 643 records at 32 pages). Those are 7B (§6).

## 1. Phase 7.0: generator, oracles, data checks

Code: `src/data/prosqa_paged.py` (generator, validator, oracles, rule probes), `src/data/prosqa_paged_batch.py` (tensors), `scripts/stage7_data_checks.py`; results in `data_checks.json`.

An episode is one taxonomy DAG delivered as K pages of at most 28 entities (the latent graph has 32 slots). Each page holds 2–3 regions of depth H (1–8 in training, 12 in the extrapolation cell), fresh in-degree-0 side nodes and, from page 1 on, regions that start from an **exit portal** of an earlier page. A region is reached from the root exactly when its source is, and reached and unreached regions are generated identically, so no page shows whether its source was reached. The target sits in a reached region and the negative option in an unreached one; both are sinks with the same in-degree. Entities carry a random unit key per episode, which is the only thing that identifies an entity across pages (slot order is shuffled on every page).

| Check | Result |
|---|---|
| Streaming oracle (BFS per page + set of reached ids) | **1.000** on every cell: train-like K 2–4, K 8, K 16, K 32 (deepest chain: span 31, up to 107 hops, 643 entities on average), K 4 at depth 12, K 1 |
| Memoryless oracle | **1.000** at span 0, **0.500** at span ≥ 1, every cell |
| Capacity oracle (memory capped at 2 / 6 / 12 / 24 / 48 reached entities) | Tracks an independent eviction count: within 0.03 on train-like episodes (e.g. cap 6: 0.798 vs 0.791), and the count is a lower bound everywhere |
| Rule probes at span ≥ 1 (option in-degree, slot position, region size, region edges, side-edge count, region last-layer size, source out-degree, source slot) | All within 3σ of 0.5 on all five cells (≈0.49–0.52) |
| Official ProsQA valid as single-page episodes | Oracle **1.000** (300/300) |

**Probe that is not at chance, by construction:** "the option's region source has a record" predicts the answer 60–62% (up to 0.9 for recency on the longest chain). Unreached regions often start from a fresh entity that has no record, while reached regions always start from a recorded portal. It needs the store, so it is not a leak in the memoryless setting, but a model with the store could use it. Every 7A table therefore also reports the **both-sources-have-records** subset (about 79% of cross-page questions).

**Correction made during 7.0:** the first capacity check demanded a 0.03 match on all cells. It fails on long episodes, because once a chain breaks the capped oracle writes less and evicts less; the count is a lower bound there. The criterion in the script now says so.

## 2. Phase 7A: what was built and run

- `src/models/keyed_store.py`: key-addressed store of (key, payload) records, with the workspace tests as methods (empty, shuffle, other episode, payloads from another episode, key swap). **New class**, not a flag on the old controllers: the old read adds one pooled vector to every slot, so it cannot return an entity's own record. Earlier stages run unchanged.
- `src/models/paged_model.py`: `PagedReasoner`. Per page: V₀ = role embedding + injected record of the slot's own key (0 if none) → the Stage 4e processor (tied, max aggregation, edge gating, 38,466 params; soft GIN-max swaps in as the control) → readout `[root, opt0, opt1, root−opt0, root−opt1]` → write `project(V_T)` for **every** slot. 69,845 parameters.
- `scripts/train_paged.py`, `scripts/stage7_eval.py`, `tests/test_prosqa_paged.py` (11 tests), `tests/test_paged_model.py` (9 tests). Full suite: 406 passed, 10 skipped.

**Given vs learned.** Given: the page adjacency (as in Stages 3–5), the entity keys and exact key lookup. Learned: roles, processor, payload projection, read injection, decoder and the reach probe head.

**Why "write every slot" and not "every reached slot".** Writing by gold reach would leak the label through which records exist. Writing everything means the model has to put "the root reaches this entity" into the payload by its own reasoning. The proposal's 7A text said "write every reached slot"; this is a deliberate change.

**Training.** 12,000 train and 600 valid episodes (generated, disjoint seeds), K 2–4, depth 1–8, random T 4–24, 6 epochs, LR 0.001, batch 32, selection on valid accuracy with an NLL tie-break (the Stage 4e recipe). No LR sweep: the smoke run reached 1.000 at LR 0.001.

| Run | Supervision | Processor | Store | Best epoch | Wall time |
|---|---|---|---|---|---|
| **7A_PL_W1** | W1 (answers + reach probe) | LIMINAL | yes | 4 | 35 min |
| 7A_PL_W0 | W0 (answers only) | LIMINAL | yes | 4 | 39 min |
| 7A_PGs_W1 | W1 | soft GIN-max | yes | 5 | 39 min |
| 7A_PL_W1_nostore | W1 | LIMINAL | **none** (learned leak probe) | 1 (early stop at 4) | 30 min |

Runs are in `phase_a/`; each has `stage7_eval.json`; `steps_sweep.json` and `data_checks.json` are alongside.

## 3. Results

### Accuracy by cell (300 episodes unless noted; K = pages, T = reasoning steps per page)

| Cell | LIMINAL W1 | LIMINAL W0 | GIN-max W1 | LIMINAL no store |
|---|---|---|---|---|
| Valid, K 2–4, depth 1–8 (T 12) | **1.000** | 1.000 | 1.000 | 0.687 |
| K 8 | 1.000 | 1.000 | 1.000 | 0.568 |
| K 16 | 1.000 | 1.000 | 1.000 | 0.536 |
| K 32, chain (span up to 31) | 1.000 | 1.000 | 1.000 | 0.518 |
| K 4, depth 12, T = 12 | **1.000** | 1.000 | **0.645** | 0.618 |
| K 4, depth 12, T = 24 | 1.000 | 1.000 | 1.000 | 0.618 |
| K 16, depth 12, T = 24 | 1.000 | 1.000 | 1.000 | 0.540 |

The no-store model is exact at span 0 (1.000 in every cell) and at chance at span ≥ 1 (0.465–0.507, 0.46–0.51 on the both-records subset), so the store is the only route for cross-page information. The same holds for the three models with the store: accuracy is 1.000 on span ≥ 1 and on the both-records subset in every cell above. **Training covered K ≤ 4 and depth ≤ 8; every other row is extrapolation** (episode length up to 8×, depth 1.5×).

### Standard ablations (valid)

| Run | No edges | Rewired | Options swapped |
|---|---|---|---|
| LIMINAL W1 | 0.483 | 0.513 | 0.000 |
| LIMINAL W0 | 0.483 | 0.514 | 0.000 |
| GIN-max W1 | 0.483 | 0.513 | 0.000 |

### Workspace tests (LIMINAL W1; accuracy on span ≥ 1 / span 0; valid | K 8)

| Test | Valid | K 8 | Expected |
|---|---|---|---|
| Baseline | 1.000 / 1.000 | 1.000 / 1.000 | – |
| Empty the store before every read | 0.507 / 1.000 | 0.495 / 1.000 | chance at span ≥ 1, span 0 unchanged ✔ |
| Read off | 0.507 / 1.000 | 0.495 / 1.000 | same ✔ |
| Write off | 0.507 / 1.000 | 0.495 / 1.000 | same ✔ |
| Store of another episode | 0.508 / 1.000 | 0.495 / 1.000 | chance ✔ |
| Right keys, payloads from another episode | 0.527 / 1.000 | 0.538 / 1.000 | chance ✔ |
| Record order shuffled | 1.000 / 1.000 | 1.000 / 1.000 | no change ✔ |
| **Pivot swap** (re-file the record of the portal the answer depends on under the other option's region source, and vice versa) | **flips 100% of 1,045 correct answers**; accuracy after swap 0.000 | **100% of 1,784** | ≥ 90% flip ✔ |
| Corrupt, then restore | 0 predictions changed | 0 | original predictions ✔ |

The other two LIMINAL/GIN runs give the same pattern (`stage7_eval.json` in each run; GIN-max: 0.495–0.538 on the three chance tests, pivot swap 100%, restore 0).

**These are the three tests the earlier workspace validation (`results/external_coupling/`) did not pass:** wrong-content records now drop accuracy to chance (before, they left it at 87.2%) and the record the answer depends on now flips the answer (before, there was no such test). The write-selection test (random against learned selection) is not a 7A question and is part of 7B.

**Official ProsQA valid as single pages (K = 1 anchor, T 12):** 300/300 for all four runs. This is the standing BFS caveat: BFS over the given facts also scores 1.000, so it shows no regression, not a Coconut match. Test was not scored (the generated data has no test split, and official test is held for a final run).

### Steps per hop (`steps_sweep.json`; 150 episodes, K 4; trained with random T 4–24)

| Page depth | T = depth − 1 | T = depth | T = depth + 1 | T = depth + 2 | T = 2 × depth |
|---|---|---|---|---|---|
| 4: LIMINAL W1 / W0 / GIN | 0.49 / 0.49 / 0.51 | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 |
| 8: LIMINAL W1 / W0 / GIN | 0.49 / 0.49 / 0.49 | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 |
| 12: LIMINAL W1 / W0 / GIN | 0.47 / 0.47 / 0.47 | **1.000 / 1.000 / 0.672** | 1.000 | 1.000 | 1.000 |

One step per hop is a lower bound for any processor (T = depth − 1 cannot reach the target). LIMINAL is exact at T = depth at all three depths, for both supervision levels. GIN-max is exact at T = depth for depths 4 and 8 and misses at depth 12 (0.67 at T = 12), exact from T = 13. That is a small, one-seed difference at the edge of the trained depth range (training depth ≤ 8).

## 4. What the results show

1. **The coupling works on leak-free data, and the test is a real one.** Cross-page accuracy is 1.000 only with an intact, correctly filed, correctly valued store. The four content tests (empty, other store, other payloads, pivot swap) all go to chance or flip every answer, and shuffling record order does nothing, so the model reads records by key and by content, not by position or by presence.
2. **Extrapolation in episode length is free once the pass works:** trained on 2–4 pages, exact on 32 pages with 643 entities, 31 pages of span and up to 107 hops. The per-page processor is the 4e one; what 7A adds is that a one-vector-per-entity payload can carry the reachability result across 31 hand-overs.
3. **Predicted "W0 fails" was wrong.** Answer-only training reaches the same 1.000 and the same workspace-test pattern. In Stage 6B answer-only training found only a shortcut, because there the graph itself had to be learned. Here the graph is given, the in-degree shortcut is removed, and the within-page task is the one answer-only training already solved in Stages 3–4. This does not say answer-only learning would find a write policy (that stays scripted).
4. **Predicted "B1 (GIN-max in the same system) ties" held**, with one cell where LIMINAL is exact at T = depth and GIN-max is not (depth 12, 0.645). That is the only separation in 7A, from one seed and one cell family. It is far smaller than the Stage 6A gap (LIMINAL exact at T = H to 48 hops against soft GIN-max at 0.45–0.95), but it is in the same direction; 7D is where it would be checked on three seeds.
5. **The learned leak probe is clean.** A LIMINAL model with no store gets span 0 exactly and chance at span ≥ 1 (also on the both-records subset), so no feature of the pages, including whether a source has a record, answers a cross-page question without the store.

## 5. Deviations from the proposal

| Item | Proposal | Done | Why |
|---|---|---|---|
| Write policy in 7A | "write every reached slot" | write **every** slot | A write set chosen by gold reach would leak the label |
| Depth extrapolation | up to 16 | 12 | Two regions of depth 16 do not fit 32 slots |
| Compute | 4–6 h for 7A | about 2.5 h wall for four runs plus evaluation | Pages are small; an epoch is 4–9 minutes |
| Extra runs | – | W0, GIN-max, no-store probe (cheap, run in parallel) | Cost was far below the estimate |
| LR sweep | one per model family | none | The smoke run reached 1.000 at 0.001; a sweep cannot change a gate that is already passed |
| Per-episode keys | 16 dims | 16 dims, unit vectors | as proposed |

## 6. Limitations

- **One seed.** Every number here is seed 0. 7D has 3 seeds.
- **The task is easy at this level.** Exact lookup, a scripted write-everything policy, a given adjacency and an unbounded store leave the model one thing to learn: put reachability into the payload and read it back. All four trained models solved it in at most two epochs, so 7A cannot separate configurations that are all at 1.000.
- **The store is unbounded.** 7A uses up to 643 records at K = 32 against 32 latent slots. The "bounded system" claim in the proposal is about the latent graph only until 7B puts a record budget on the store.
- **The activity gate, halting, persistence and the edge adapter are off.** 7A says nothing about whether they earn their place. That is what 7B and 7C test.
- **Keys and the adjacency are given.** Both are scripted in the sense that `relation_edges` is.
- **The record-existence probe (§1) is not at chance with the store.** Reported on the both-records subset throughout; the model results are 1.000 on both.
- **Generated data only.** The official-valid anchor is one page per example and is not independent of the earlier stages.
- **No baseline other than the GIN-max swap.** B2 (more latent state, no store) and B3–B5 are 7B/7D.

## 7. Next steps (need the user's OK)

- **7B** (proposal §7): learned write selection under a record budget, learned halting under a step budget, W0 / W1 / W2, with B1 and B2. This is where the activity gate and halting get a job, and where the budget makes the unbounded-store caveat go away. Estimated cost from 7A's timings: about 4–6 h of wall time for the main runs.
- **7C** (paged store, fetch choice, persistence, follow-ups) after 7B.
- Open decisions from the proposal still apply (parsed facts vs the Stage 6 text front end; whether to add a DNC baseline).


---

# Stage 7B: learned write selection under a record budget, learned halting under a step budget (seed 0)

Code: `src/models/budgeted_model.py`, capped `KeyedStore.write(cap=…)`, `scripts/train_budgeted.py`, `scripts/stage7b_eval.py`, `scripts/stage7b_pressure.py`, `tests/test_budgeted_model.py` (11 tests). Runs: `phase_b/` (one folder per run, `stage7b_eval.json`, logs). Valid and generated cells only; **test not scored.** One seed.

## 1. Design (and one change to the task)

- **Record budget R = 4:** the store keeps at most 4 records (least recently written evicted first; ties by gate score); a page writes at most 4. `pressure.json`: at R = 4 an oracle that writes every reached entity scores 0.71 (training distribution), 0.58 (K8), 0.55 (K16), 0.52 (K32 chain); write-every-exit 0.60 / 0.64 / 0.68 / 0.87; random selection at the same count 0.51–0.56; the ideal selective writer (reached exits only) 0.998 / 0.986 / 0.957 / 0.996. So the budget binds, and selection is what meets it.
- **Exit cue (change from 7A):** in the generator an exit is a random non-option node of a region, so which entities will be needed later cannot be known when a page is read, and selection would be impossible. Exits therefore get a given role-3 cue ("continues on a later page") on their own page, reached and unreached alike (tests: reached fraction of exits 0.2–0.8; "more exits" does not predict the target). The model must decide which exits the root reaches and write only those. Off by default; 7A results are unchanged.
- **Write gate:** `g_i = gate_head(V_i)`; write slots with g > 0, top 4; payload scaled by sigmoid(g). **Halting:** halt head on the pooled state and its per-step change; stops at the first step with p > 0.5, capped by the remaining episode budget (1.25 × the oracle's steps; the oracle's step count for a page is the step at which its reach set stops growing). Steps are charged, not skipped (all T steps are computed).
- **Supervision:** W0 answers only (no halting: a fixed 12-step schedule, trained with random T 4–24); W1 = W0 + reach probe + halt labels (training stops at the gold fixed-point step + 0–3); W2 = W1 + gate labels (reached exit portals; gold selection teacher-forced with probability 1 → 0 over the first 2 epochs). **All labels come from the input graph (process supervision); halting exists only under W1/W2.**
- **B1:** soft GIN-max in the same system (W2). **B2 (my reading of "persistence only"):** no store; the previous page's whole latent state (keyed) is carried into the next page, W1 supervision, no gate. It holds about 30× more floats than the store but reaches only one page back.

## 2. Results (accuracy over all questions; "free" = no step budget)

| Run | valid K2–4 | K8 | K16 | K32 chain | K4 H12 |
|---|---|---|---|---|---|
| Ceiling: ideal selective writer at R = 4 (span ≥ 1) | 0.999 | 0.986 | 0.956 | 0.995 | 0.999 |
| **7B_PL_W2** (full, LIMINAL) | **0.999** | **0.991** | 0.942 | **0.993** | 0.947 |
| 7B_PGs_W2 (B1, GIN-max) | 0.999 | 0.991 | 0.941 | 0.995 | 0.894 |
| 7B_PL_W1 (write from answers) | 0.901 | 0.724 | 0.605 | 0.612 | 0.760 |
| 7B_PL_W0 (answers only, no halting) | 0.883 | 0.734 | 0.620 | 0.683 | 0.756 |
| 7B_B2persist_W1 (B2) | 0.969 | 0.759 | 0.557 | 0.985 | 0.940 |

Questions per cell: 1,645 / 2,084 / 2,078 / 2,400 / 1,052 (span ≥ 1: 1,045 / 1,784 / 1,928 / 2,325 / 752), so the 95% half-width is about ±0.01–0.02 on the 0.9–1.0 cells.

**Step budget (W2; cells K8 / K16 / K32 / H12):** with its own halting the model stays under the 1.25 × oracle budget (steps used 1.00× the oracle) and accuracy equals "free". The same budget spent as an equal share per page (halting off) gives 0.74 / 0.67 / 0.65 / 0.81 (valid 0.83), so halting is what makes the budget workable on pages of varying depth. W0's fixed schedule uses 2.9× the oracle's steps when free and falls to 0.76 / 0.60 / 0.55 / 0.55 / 0.68 under the budget (valid / K8 / K16 / K32 / H12 respectively: 0.76, 0.60, 0.55, 0.55, 0.68).

**Selection controls (W2, valid / K8, span ≥ 1):** gold selection 0.999 / 0.990 (the same as the learned gate; gate precision 1.0, recall 0.999); random selection at the same count 0.53 / 0.50; top 4 by gate without the threshold 0.90 / 0.74 (junk records evict needed ones); record budget 2 instead of 4: 0.97 / 0.94, budget 8: 1.00 / 1.00. Accuracy falls as the budget tightens, as the capacity oracle predicts.

**Workspace tests (W2):** empty store, other-episode store, read off, write off → 0.49–0.51 at span ≥ 1, with span 0 unchanged (1.000). Pivot swap flips 99.7% (valid) and 98.3% (K8) of the correct answers. The wrong-payload and shuffle tests are not repeated: with selective writing the existence of a record already says "reached", so they no longer isolate payload content. Standard ablations (valid): no edges 0.52, rewired 0.51, options swapped 0.001. Official valid as K=1: 1.000 (BFS over the given facts also scores 1.000).

**W0 / W1:** write-gate precision 0.19–0.21, recall 0.60–0.68. Replacing their selection by the gold one gives 0.998 / 0.999 (valid) and 0.98 (K8), so the read side, processor and payload are fine; **the write policy is what answer-only and probe-only training fail to learn**, the same pattern as the 6B mention gate.

## 3. Gate and predictions

Gate: full system ≥ 0.95 on the pressure cells **and** above B2 beyond the CI.
- ≥ 0.95: K8 0.991 and K32 0.993 pass. **K16 0.942 narrowly misses.** The budget's own ceiling there is 0.956, so the model reaches 98.5% of it; the shortfall comes from R = 4 against 5–12 pending portals on 16-page episodes. Depth-12 pages: 0.947.
- Above B2: K8 (0.991 vs 0.759) and K16 (0.942 vs 0.557) by a wide margin. **On the K32 chain B2 ties** (0.985 vs 0.993). That cell is built from chains in which each needed portal sits on the previous page, so one-page carry suffices and the cell does not test the store. Valid and depth 12: B2 0.969 and 0.940 vs 0.999 and 0.947, a small and partly overlapping difference.
- **Verdict: mostly passed, with two named exceptions (K16 below 0.95 by 0.008; no separation from B2 on the K32 chain), not a clean pass.**

Proposal predictions: *W0 fails*, held this time (7A's answer-only success used a scripted write-all). *B1 ties*, held (the one difference is depth 12, 0.947 vs 0.894, one seed). *B2 fails once pending portals exceed what carry holds*, held on K8 / K16, not on the one-page-chain cell. *A fixed step count fails on deep pages under the same budget*, held.

## 4. Limits

- One seed. K16 and depth 12 are within about ±0.02 of the gate line.
- The gate and halt heads rely on process labels (W2); no answer-only configuration learned either. The learned halter never faced a binding budget, so the result shows it is near the oracle, not how it handles scarcity.
- Exits are cued; keys, page adjacency and exact lookup are still given; the store has 4 records of 16 floats.
- B2 is one loose reading of "more latent state" and is weak by construction on skip-page chains; the K32 chain cell favours it.
- Soft GIN-max reproduces the full system's results, as in Stages 5 and 6: this stage tests the system, not the processor.

## 5. Next (need the user's OK)

7C (mode B: learned fetch choice, stop decision, follow-ups; seed 0) and 7D (3 seeds, all component ablations, B3–B5, test once). Before 7D: a stronger B2 (longer carry), K16 with R = 6, and a label-free route to the gate (not tried here).


---

# Stage 7C: mode B (the model fetches pages from a page store), seed 0

Code: `src/data/prosqa_fetch.py`, `src/models/fetch_model.py`, `scripts/train_fetch.py`, `scripts/stage7c_eval.py`, `tests/test_fetch_model.py`. Runs: `phase_c/`. Valid and generated dev cells only; test not scored in this phase (see 7D for final scoring).

## Design

One query per episode (root + two option keys). The options' page is found by an index lookup on the option keys (scripted). The model starts on the root page and then picks the next page among **candidates** (unfetched pages whose region-source key has a record in its own store, i.e. a portal it wrote as reached); a **stop head** decides when to answer; a fetch budget caps pages processed (generous = reachable pages + 1, tight = chain length + 1). Page processing, write gate (record budget 4), learned halting: as in 7B. Labels (process supervision from the graph): 7B's W2 labels + stop (options' page processed) + fetch (a candidate on the root → options chain). Variant `nofetchlab` drops the fetch labels. Follow-up questions (persistence across queries) and the optional edge adapter were **not built**.

**Design limit found:** when fetching forward from the root, nothing visible separates a reached page on the chain from a reached dead end, except that the options' page is recognised by the index. The learned fetch order can therefore only be a mild improvement over a random order; the tight budget cannot be met by planning, only by luck.

## Results (accuracy, 0.5 credit if the row stops before the options' page; generous budget; fetches per chain page in brackets)

| Run | valid K2–4 | K8 | K16 | K32 chain | K4 H12 |
|---|---|---|---|---|---|
| 7C_PL_W2 (LIMINAL, fetch labels) | 0.994 (1.00) | 0.960 (1.01) | 0.887 (1.00) | 0.853 (0.81) | 0.575 (1.00) |
| 7C_PGs_W2 (GIN-max, B1) | 0.999 (1.00) | 0.967 (1.00) | 0.863 (0.99) | 0.867 (0.82) | 0.505 (0.85) |
| 7C_PL_nofetchlab | 0.991 (1.05) | 0.950 (1.13) | 0.843 (1.12) | 0.827 (0.81) | 0.425 (1.09) |

Order controls at the same budget (valid / K8 / K16, LIMINAL): random order 0.996 / 0.967 / 0.867; oracle order 0.996 / 0.978 / 0.920. Under the **tight** budget learned vs random: K8 0.948 vs 0.923, K16 0.860 vs 0.810 (no-fetch-label variant: 0.885 vs 0.927 and 0.783 vs 0.810, i.e. worse than random). No edges 0.50, rewired 0.49.

**Where the errors are:** among rows that were answered, accuracy is 0.976 (K8), 0.960 (K16), 1.000 (K32 chain); the shortfall is rows that never reach the options' page (answered 0.967 / 0.840 / 0.707). Every such row in K16 and K32 stops because **no candidate is left**: the next chain portal has no record, never because the stop head fired early. Consistent with a per-page write miss of about 1.5% compounding over 7–16 pages. Depth 12: answered 98% but only 0.577 correct when answered (7B's mode A reached 0.947 there; 7C trains on one query per episode, so it sees far fewer deep span ≥ 1 pages).

## Gate and reading

Gate: full system ≥ 0.95 within the fetch budget. **Met on the training distribution and 8 pages (0.994 / 0.960); not met on 16 pages (0.887), the 32-page chain (0.853) or depth 12 (0.575).** The learned fetch order is a small gain over random only with fetch labels. GIN-max again ties. The stage shows that a model can drive a page store with learned write, halting, fetch and stop, but the long-chain regime is limited by per-page write reliability, which mode A also shows (7B K16 0.942).


---

# Stage 7D (in progress): seeds, depth sweep, established-architecture baselines

Written 2026-11-17. Dev results only; test is scored once per final run and has not been scored. Run folders: `phase_d/`.

## 7D.1 Depth sweep, 10 seeds (LIMINAL W2 vs GIN-max W2, same system)

`scripts/stage7d_depth.py`, K = 4 episodes whose pages all have inner depth H, 300 episodes per depth, learned halting, no step budget. Training saw H <= 8. Seeds 0-9 each (seed 0 = the 7B runs). Raw data: `phase_d/depth_sweep.json`, log `phase_d/depth_sweep.log`.

| H | LIMINAL mean (sd) | GIN-max mean (sd) | diff [95% CI over questions] | seeds LIMINAL > GIN |
|---|---|---|---|---|
| 6 | 0.998 (0.001) | 0.998 (0.001) | -0.000 [-0.001, +0.001] | 2/10 |
| 8 | 0.999 (0.000) | 0.999 (0.001) | +0.000 [-0.000, +0.001] | 4/10 |
| 9 | 0.997 (0.002) | 0.997 (0.006) | +0.001 [-0.001, +0.002] | 4/10 |
| 10 | 0.980 (0.057) | 0.994 (0.015) | -0.014 [-0.017, -0.012] | 4/10 |
| 11 | 0.948 (0.084) | 0.950 (0.094) | -0.002 [-0.008, +0.003] | 5/10 |
| 12 | 0.923 (0.101) | 0.810 (0.175) | +0.113 [+0.104, +0.123] | 7/10 |
| 13 | 0.875 (0.146) | 0.625 (0.177) | +0.250 [+0.236, +0.265] | 9/10 |

Reading. Tie up to H = 9 (GIN slightly ahead at H = 10). At H = 12-13 LIMINAL leads on average; at H = 13, 6 of 10 LIMINAL seeds stay at about 0.99, while 6 of 10 GIN seeds are at chance (0.48-0.52). Seed variance is large (LIMINAL seeds 3, 4, 9 degrade from H = 10). The CIs are over questions, not seeds, and understate the uncertainty; the "seeds" column pairs by seed index, which is arbitrary; no seed-level rank test has been run. The earlier 3-seed table (tie except H = 12) could not show this. Caveats: advantage only beyond training depth; process labels, given graph and keys, synthetic task; the contribution of learned halting (vs the processor alone) is not separated.

## 7D.2 Memory baselines, answers only (flat fact stream): chance

EntNet, GRU, tied transformer (75-93k parameters) over the fact stream (facts of pages 0..p, then the query), answers-only training, same data and schedule as the paged models. Entities as random unit keys (3 seeds each, `phase_d/7D_B_*`) or as learned 64-dim embeddings of random per-episode names (lr sweep 3e-4 / 1e-3 / 3e-3, `phase_d/sweep2`).

| Family | best valid over the lr sweep (learned names) | keys, 3 seeds |
|---|---|---|
| EntNet | 0.517-0.521 | about 0.50 |
| GRU | 0.520-0.524 | about 0.50 |
| Transformer | 0.527-0.528 | about 0.50 |

Train accuracy about 0.50 on every run. **This is not a like-for-like comparison and must not be read as "these architectures cannot do the task".** LIMINAL and GIN-max (W2) got the adjacency (entities in slots, edges from the facts), exact key lookup in a store, and process labels (reach probe, halt, write gate). The baselines got none of these. Even LIMINAL without process labels (W0: answers only, still with the graph) fell to 0.883 valid / 0.734 K8. The baselines also stayed at 0.50 on the easy curriculum, which points at the setup. What the result supports: under answers-only supervision and no given graph, these three did not learn this task under this budget.

Follow-up (7D.3, below when finished): the same baselines given the same advantages.

## 7D.3 Baselines given the same advantages (dev, 2026-11-17)

Added to `scripts/train_stream.py` / `src/models/memory_baselines.py`: `--aux-weight 1.0` (per-fact reachability probe, labels = BFS reach of each fact's source and target from the root, computed from the input graph, like the paged models' probe) and, for the transformer only, `--edge-mask` (a token may attend only to tokens sharing an entity: the line graph of the facts; given adjacency). Still missing for the baselines: the keyed store, write-gate and halt labels. Parameters with learned 64-dim names: EntNet 165k, GRU 161k, transformer 153k (LIMINAL ~76k).

| Run (probe on) | valid | K8 | K16 | K32 chain | H12 |
|---|---|---|---|---|---|
| Transformer + edge mask, seeds 0/1/2 | 0.940 / 0.941 / 0.944 | 0.764 / 0.757 / 0.763 | 0.669 / 0.654 / 0.653 | 0.591 / 0.564 / 0.570 | 0.505 / 0.481 / 0.461 |
| GRU, seed 0 | 0.525 (chance) | not evaluated | | | |
| EntNet, seed 0 | 0.521 (chance) | not evaluated | | | |
| LIMINAL W2 (3 seeds) | 0.999-1.000 | 0.988-0.991 | 0.942-0.946 | 0.993-0.995 | 0.946-1.000 |

Reading: adjacency plus the probe is what lets a transformer learn at all (answers-only runs: 0.50), but it stays 6 points below on valid and degrades on longer tasks; the probe alone does not help sequential models. One seed for GRU and EntNet; the transformer has no store, gates or halting, so this is not a fully matched comparison. Dev only; test not scored. Run folders `phase_d/7D_aided_*`, logs `phase_d/aided/`.

## 7D.4 Final scoring: test streams (scored once per run) and the U upper bound

2026-11-17. `scripts/stage7d_eval.py --split test`, 18 runs (3 seeds each of LIMINAL W2, GIN-max W2, B2 persist, L no-store, U merged, aided transformer), one lock file `test_scored.json` per run. Test streams are generated with the seeds "test" / "test_cell", disjoint from valid. Accuracy over all questions, learned halting, no step budget; mean over seeds with [min, max]. U was also rerun on dev (3 seeds, all cells 1.000), after the earlier out-of-memory.

| Family | standard | K8 | K16 | K32 chain | K4 H12 |
|---|---|---|---|---|---|
| LIMINAL W2 | 0.999 [0.999, 0.999] | 0.981 [0.979, 0.982] | 0.939 [0.936, 0.942] | 0.997 [0.996, 0.998] | 0.970 [0.951, 0.998] |
| GIN-max W2 | 0.999 [0.999, 0.999] | 0.980 [0.980, 0.981] | 0.940 [0.936, 0.942] | 0.996 [0.995, 0.996] | 0.841 [0.661, 0.959] |
| B2 persist (W1) | 0.966 | 0.781 | 0.583 | 0.988 | 0.923 [0.918, 0.929] |
| L no store | 0.685 [0.679, 0.689] | 0.574 | 0.538 | 0.514 | 0.638 |
| U merged (all facts, one graph, no store) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Aided transformer (edge mask + probe) | 0.928 [0.921, 0.935] | 0.778 | 0.644 | 0.561 | 0.502 [0.492, 0.512] |

Reading. Test agrees with dev for every family (differences within about 0.02 except B2 K8 0.781 vs 0.759 dev). LIMINAL and GIN-max tie on standard, K8, K16 and the K32 chain; at depth 12 the 3-seed means are 0.970 vs 0.841 with GIN's seed range 0.661-0.959 (the 10-seed dev sweep is the evidence for the depth gap; test is 3 seeds). U = 1.000 means the answers are fully determined by the facts and the single-graph 4e recipe solves them when nothing has to be stored: the store system loses 6 points at K16 (0.94 vs 1.00) to the record budget and write misses, so the pages/store are costing accuracy there, not helping beyond what a single graph already does. B2 collapses at K8/K16 (0.78, 0.58) and ties on the K32 chain (0.988) where the chain needs no selection. The aided transformer is below the structured models on every cell and at chance at depth 12. Not scored on test: the answers-only baselines (chance on dev), aided GRU and EntNet (chance on dev), seeds 3-9 of the depth sweep (dev only).


---

# Stage 7E (in progress): why does LIMINAL extrapolate better? (2026-11-18)

Dev only; no test data touched; no training except the two seed-1 hybrids. Runs in `phase_e/`.

## 7E.1 Halting vs processor (`scripts/stage7e_halting.py`, the 20 checkpoints of 7D.1, K = 4, 300 episodes per depth)

Three step conditions on the same questions: learned halting (7D.1), oracle step count per page (`gold_halt`), 24 fixed steps (no halting).

| H | learned: LIMINAL / GIN / diff | oracle steps: LIMINAL / GIN / diff | fixed 24: LIMINAL / GIN / diff |
|---|---|---|---|
| 8 | 0.999 / 0.999 / +0.000 | 0.999 / 0.999 / +0.000 | 0.987 / 0.804 / +0.183 |
| 10 | 0.980 / 0.994 / -0.014 | 1.000 / 0.996 / +0.003 | 0.987 / 0.796 / +0.191 |
| 11 | 0.948 / 0.950 / -0.002 | 0.998 / 0.983 / +0.015 | 0.985 / 0.790 / +0.195 |
| 12 | 0.923 / 0.810 / +0.113 | 0.999 / 0.962 / +0.037 | 0.988 / 0.786 / +0.202 |
| 13 | 0.875 / 0.625 / +0.250 | 0.998 / 0.924 / +0.075 | 0.980 / 0.801 / +0.179 |

Reading (10 seeds each; seed-level spread is large, no seed-level test run):
1. **Most of the depth lead under learned halting is a halting effect.** With the exact step count the H = 13 gap falls from +0.25 to +0.075, and LIMINAL is at 0.998 on every seed. The remaining gap comes from GIN seeds that stay below 1.0 (s2 0.942, s4 0.484, s7 0.866).
2. **A processor difference remains: robustness to extra steps.** At 24 steps LIMINAL stays at 0.96-1.00 per seed; GIN-max falls to 0.61-0.75 on seeds 0, 2, 6, 7 (even at H = 8, inside the training depth), and stays above 0.97 on seeds 1 and 3. So the fixed point is stable for LIMINAL and not reliably for GIN-max, which is probably why learned halting hurts GIN more. This is a statement about step-count robustness, not about reachability in depth.
3. The process labels are unchanged: the halting head and step schedule here are trained from the input graph (W2).

## 7E.2 Component swap (seed 1 only so far)

`src/models/hybrid_processor.py` crosses the two differences between the layers: message = pairwise MLP phi(v_i, v_j, e) or the raw neighbour state; update = GRU cell or residual MLP + LayerNorm. Everything else (max aggregation, soft edge weights, tied steps, store, halting, labels, training recipe, seeds) is as in 7D. Processor parameters: LIMINAL 38,466; GIN-max 38,377; `hyb_pair_ln` 38,475; `hyb_raw_gru` 24,960 (fewer; a confound).

| Seed 1, valid select score | depth 12 / 13, learned | depth 12 / 13, oracle steps | depth 8 / 12, fixed 24 |
|---|---|---|---|
| LIMINAL | 0.963 / 0.669 | 0.999 / 0.998 | 0.997 / 0.967 |
| GIN-max | 0.688 / 0.492 | 0.999 / 0.998 | 0.992 / 0.991 |
| hyb_raw_gru | 0.834 / 0.670 | 0.997 / 0.999 | 0.997 / 0.998 |
| hyb_pair_ln | 0.588 / 0.546 | 0.999 / 0.998 | 0.999 / 1.000 |

**One seed cannot separate the components.** Seed 1 is a seed where GIN is already robust to overshoot (0.99), so all four are robust; with oracle steps all four are at 0.997-0.999. The question (which component gives LIMINAL's robustness) needs the seeds where GIN breaks (0, 2, 6, 7). Not run; needs the user's OK (8 runs, about 2-3 h).

## 7E.2 result: hybrids on seeds 0, 1, 2, 6, 7 (added 2026-11-18)

Both hybrids trained on seeds 0, 2, 6, 7 (plus 1 above); all 10 runs reach best valid select score 0.9994-1.0000. Seeds 0, 2, 6, 7 are the ones where GIN-max breaks under 24 steps, so the seed choice favours showing a difference (selected on the baseline's failure). Evaluation as 7E.1 (`phase_e/halting_all.*`, `depth_all.*`); means over the 5 seeds; LIMINAL and GIN numbers are the same checkpoints as in 7D.

| 5-seed mean | fixed 24 steps H8 / H13 | oracle steps H12 / H13 (min seed at H13) | learned halting H12 / H13 |
|---|---|---|---|
| LIMINAL (pairwise msg + GRU) | 0.989 / 0.972 | 0.999 / 0.998 (0.998) | 0.984 / 0.928 |
| GIN-max (raw msg + residual LN) | 0.738 / 0.736 | 0.993 / 0.960 (0.866) | 0.768 / 0.534 |
| hyb_raw_gru (raw msg + GRU) | 0.997 / 0.998 | 0.998 / 0.998 (0.998) | 0.733 / 0.666 |
| hyb_pair_ln (pairwise msg + residual LN) | 0.989 / 0.993 | 0.999 / 0.998 (0.998) | 0.899 / 0.841 |

Per-seed fixed-24 accuracy at H8 on seeds 0, 1, 2, 6, 7: LIMINAL 1.00 / 1.00 / 1.00 / 0.98 / 0.97; GIN 0.66 / 0.99 / 0.75 / 0.62 / 0.66; hyb_raw_gru 0.99 / 1.00 / 1.00 / 1.00 / 1.00; hyb_pair_ln 0.99 / 1.00 / 1.00 / 0.96 / 1.00.

Reading:
1. **Robustness to extra steps does not come from one component.** Changing only the update (GRU, `hyb_raw_gru`) or only the message (pairwise MLP, `hyb_pair_ln`) restores it on every seed where GIN-max fails. GIN-max's fragility needs both GIN choices at once (raw neighbour state as the message and a residual + LayerNorm update). We did not test why; a plausible reading is that either a learned message or a gated update gives the fixed point a stable form, but that is not shown.
2. **With the exact step count, LIMINAL and both hybrids are indistinguishable** (0.998 at H13 on every seed); only GIN-max trails (0.960, one seed at 0.866). So at the oracle schedule the architecture differences are small.
3. **Learned halting does not separate them cleanly.** At H13 the means are LIMINAL 0.928, hyb_pair_ln 0.841, hyb_raw_gru 0.666, GIN 0.534; seed spread is large (some seeds of every model at about 0.5) and 5 seeds is too few for a ranking. Halting accuracy is a property of the halt head plus the processor together, and was not isolated here.
4. **Parameter confound:** hyb_raw_gru has 24,960 processor parameters against about 38.5k for the others, and is still robust, so size does not explain it.
5. Process labels, given graph, keys and synthetic task: as in 7D.

**Net for the question "why does LIMINAL extrapolate better":** (a) most of its learned-halting depth lead is a halting effect (7E.1); (b) the remaining processor-level difference from GIN-max is stability when the step count overshoots the fixed point, which either of LIMINAL's two design choices is enough to give; (c) with the right step count the lead is gone. This does not support a claim that LIMINAL's message passing is better at reachability.


---

# Stage 7F (2026-11-25): selective propagation, three signal designs (smokes and diagnostics only)

**Status: no benefit shown. Seed 0 only, LIMINAL only, short schedule (4,000 episodes, 4 epochs), valid (dev) data only; test not touched. No full runs.**

## 7F.1 Design

`src/models/selective_base.py` (shared), `selective_separate.py`, `selective_shared.py`, `selective_trunk.py`; `scripts/train_budgeted.py --version`. Each step, every slot gets send / write / halt logits from [V, change in V]:

- **separate** (6,243 control parameters): three independent MLPs.
- **shared** (6,247): one scalar score, with a learned scale and threshold per decision. One threshold would contradict itself ("stop when nothing is high" vs "write what is high at the end").
- **trunk** (6,339): one hidden layer, three linear outputs.

Page halt logit = -max over slots. W2 labels (process supervision) for halt and write; send has no label, only the task losses plus `send_cost` x mean sigmoid (default 0.01, chosen without tuning). `--send-open` = always-send control.

**Gate correction before any training.** The first base used a soft gate. All three implementing agents found that it does not silence a sender: under max aggregation a near-zero message still competes in the max. The gate is now hard with a straight-through backward pass. Tested: a closed sender equals a removed edge on all 3 versions x 4 processors.

Regression: the 7B seed-0 checkpoint reproduces exactly (0.99939, same NLL). Full suite 484 passed, 10 skipped, 3 failed; the 3 are the frozen model's README line endings (a branch switch), unrelated to 7F, not yet restored.

## 7F.2 Results (valid, learned halting; "open" = fraction of slots sending)

| Run | best valid | last valid | last, oracle steps | last, 24 steps | open (last) |
|---|---|---|---|---|---|
| separate, cost 0.01 | 0.999 | 0.999 | 0.999 | 0.999 | 1.00 |
| separate, always send (control) | 0.999 | 0.999 | 0.999 | 0.999 | 1.00 |
| separate, cost 0.1 | 0.695 (epoch 0) | 0.544 | 0.533 | 0.544 | 0.03 |
| separate, cost 1.0 | 0.558 (epoch 0) | 0.505 | 0.534 | 0.514 | 0.03 |
| trunk, cost 0.01 | 0.842 (epoch 0) | 0.806 | 1.000 | 0.999 | 1.00 |
| trunk, always send | 0.804 | 0.804 | 0.999 | 0.999 | 1.00 |
| shared, cost 0.01 | 0.537 | 0.528 | 0.543 | 0.539 | 0.18 |
| shared, always send | 0.864 (epoch 2) | 0.855 | 0.968 | 0.696 | 1.00 |

## 7F.3 Reading

1. **The comparison of send gates is empty so far.** Gates either never close (cost 0.01: separate, trunk) or close almost completely and the model falls to chance (cost 0.1 and 1.0). No run found a useful middle.
2. **Likely cause, not tested:** the cost acts while the model is still learning to propagate (train accuracy 0.56 at the end of epoch 0), and a closed sender's message is removed, so it returns no task gradient. A collapse can then lock in.
3. **Trunk: the learned stopping fails, independently of the gate** (0.804 always-send; 0.999 with oracle steps). Processor and writing are fine.
4. **Shared: two effects.** Closing senders accounts for most of the collapse (0.537 -> 0.864 when sending is fixed open). Even then it trails separate, and its write recall is 0 at 24 fixed steps: the score of a settled exit falls below the write threshold, the conflict predicted for one score. The learned thresholds stayed ordered (write below halt) in the gated run.
5. Separate control heads are the only design here that learns all decisions, and it ties the always-send control.

Caveats: one seed, no depth cells, no GIN-max arms, reduced schedule; "best" is the maximum over 4 epochs of valid. Not a ranking of designs. Stop-when-settled (no gate) is not run yet.
