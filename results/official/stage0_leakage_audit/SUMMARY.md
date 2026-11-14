# Stage 0 — Leakage Audit of the Existing ProsQA Pipeline

**Date:** 2026-11-13
**Status:** Complete
**Scope:** Read-only audit of the data pipeline behind the Iteration 4 (89%), E1–E10 and external-coupling results.

## Purpose

Before trying to compete with Coconut on ProsQA, check whether the existing numbers are measured on the same task Coconut reports, and whether the input pipeline leaks the answer.

## What was checked

1. Structure of the official ProsQA splits (`DATA/PROSQA/prosqa_{train,valid,test}.json`).
2. A breadth-first-search (BFS) oracle over the JSON `edges` field.
3. A trivial heuristic applied to the records produced by `ProntoQAAdapter.load_prosqa_curriculum`, with and without `dag_filtered=True`.
4. Iteration 4 model capacity (`results/iteration_4/config.yaml`) against graph sizes.

## Results

### Official test split

| Quantity | Value |
|---|---|
| Examples | 500 |
| Nodes per graph | mean 22.8, min 14, max 28 |
| Edges per graph | mean 35.8, max 54 |
| Graphs with more than 16 nodes | 99.8% |
| Hop counts (`len(steps)`) | 3: 202, 4: 217, 5: 69, 6: 12 |
| BFS oracle accuracy over `edges` | 100% |

The official test split has **no 1- or 2-hop questions**. The "Depth 1/2/3" sets used in earlier reports are curriculum slices that truncate the proof (`steps[depth-1]` becomes the target). They are not the official benchmark.

### Answer leak in DAG filtering

`load_prosqa_curriculum(dag_filtered=True)` keeps only the facts whose endpoints are both forward-reachable from the root, then adds the negative option's name. The negative option is unreachable by construction, so **it never appears in any relation fact**.

Trivial rule tested: *"predict the option that appears in at least one relation fact."*

| Loader setting | Depth slice | n | Trivial-rule accuracy |
|---|---|---|---|
| `dag_filtered=True` | 1 | 500 | **100.0%** |
| `dag_filtered=True` | 3 | 500 | **100.0%** |
| `dag_filtered=False` | 1 | 500 | 0.0% (rule never fires) |
| `dag_filtered=False` | 3 | 500 | 0.0% (rule never fires) |

The filtered input already contains the answer as a presence/absence cue. E2's earlier 50% showed only that one particular model configuration did not pick up the cue. It does not show the cue is absent.

### Slot capacity

Iteration 4 uses `latent_slots: 16` with routing `entity_id % 16`, while 99.8% of test graphs have more than 16 nodes. Distinct entities in the same example therefore share slots, which creates false shortcut edges. This matches the E1b finding of 60.4% on exact 3-hop questions without filtering. It also uses `reasoning_steps: 4`, while test questions need up to 6 hops.

## What this means for earlier results

| Result | Status after this audit |
|---|---|
| Iteration 4: 89.0% on D3 (filtered) | Measured on leaky input; not comparable to Coconut |
| E8: 87.33% ± 0.84% across seeds (filtered) | Same caveat |
| E9: D4 87.6%, D5 82.7% (filtered) | Same caveat |
| External coupling: 86.9% across 7 seeds (filtered) | Same caveat, plus the issues in the coupling review (only the decoder head is retrained; write gate fixed at 2·depth/16; options reach the decoder only through the workspace) |
| E1b unfiltered: 79.2% on D3 slice, **60.4% on exact 3-hop**, 64.8% at D4 | Closest existing number to a fair score, but still curriculum-sliced and capacity-limited |

The internal latent-graph mechanism has not been ruled out. The existing numbers just don't measure it fairly.

## Decisions taken

1. All future ProsQA numbers are on the **official splits, unfiltered**, with the original question (root vs. target / neg_target) and a per-hop breakdown.
2. Entities are mapped to **per-example local names** (`e0..e{N-1}`, randomly permuted) with **N = 32 ≥ 28** slots, so no two entities ever share a slot.
3. Leakage probes (heuristics that should score about 50%) must pass **before** any model result is reported.
4. Model selection uses the **validation split only**. The test split is scored once per final run.

## Next stage

- **Stage 1:** leak-free data loader, vocabulary with guaranteed one-to-one slot mapping, leakage probes, official evaluation harness.
- **Stage 2:** training pipeline (32 slots, 8 reasoning steps, external workspace off, validation-based selection).
