# Stage 5 — Learned Baselines on the Same Fact Inputs (proposal)

**Date:** 2026-11-14
**Status:** Proposal only. Nothing is built or run. It needs the user's OK before Phase A starts.
**Why this stage:** the [Stages 0–4 review](../review_stage0-4/SUMMARY.md) found that the only reference point so far is BFS. Without learned baselines we can't say what LIMINAL contributes beyond a graph network built for the task.

## Question

On the same inputs, with the same protocol, **does LIMINAL do better than standard learned models?** That is the 4d/4e results: official test, depth and size extrapolation, and step-rate stability.

Two sub-questions:
1. Is LIMINAL's depth extrapolation explained by **max aggregation and weight tying alone**, which any aligned GNN has?
2. How much is the **given adjacency** worth? We test this with a transformer that sees the same slots but no edges.

## What stays fixed (fairness controls)

Everything except the processor, the part that runs between encoding and readout, is shared with LIMINAL 4d/4e:

| Component | Shared setting |
|---|---|
| Data | Official loader, local names `e0..e31`, `relation_direction: reversed`, `bidirectional: false` |
| Encoder | LIMINAL's `Encoder` (entity routing → 32 slots, `V_0`) |
| Edges | `E_0` built from the relation facts (graph baselines only) |
| Readout + decoder | Query readout `[root, opt0, opt1, root−opt0, root−opt1]` → the same decoder |
| Optimiser | AdamW, warmup + cosine, grad clip 1.0, batch 32, 6 epochs, patience 3 |
| Selection | Valid only; tie-break on valid NLL (+ reach loss when the probe is on) |
| Probe | The same `reach_head` and `reach_weight = 1.0` where marked |
| Parameter budget | 70k ± 20%; exact counts reported |

Swapping only the processor means any difference comes from the processor.

## Models

| ID | Processor | Weight-tied across steps? | Steps | Reach probe | What it tests |
|---|---|---|---|---|---|
| B1 | GIN, sum aggregation | No (8 layers) | 8 fixed | No | Standard GNN baseline |
| B2 | GIN, max aggregation | No (8 layers) | 8 fixed | No | Is max enough without weight tying? |
| B3 | GAT (4 heads) | No (8 layers) | 8 fixed | No | Attention-based GNN |
| B4 | GIN, max aggregation | **Yes** | random T 4–24 in training | No | Aligned GNN, the counterpart of LIMINAL 4d |
| B5 | GIN, max aggregation | **Yes** | random T 4–24 | **Yes** | Aligned GNN + step supervision, the counterpart of LIMINAL 4e |
| B6 | GIN, max aggregation | No (8 layers) | 8 fixed | Yes, per layer | Does the probe help without weight tying? |
| B7 | Transformer over slots, **no edges** | No (4 layers) | 4 fixed | No | Value of the given adjacency |
| B8 | Transformer over slots, **no edges** | **Yes** | random T 4–24 | Yes | Can attention learn BFS from step labels alone? |
| L4d / L4e | LIMINAL 4d and 4e (existing runs, not retrained) | Yes | random T 4–24 | No / Yes | Reference |

Notes:
- **GIN and GAT** use the same masked neighbour set as LIMINAL (`E_0 > 0`, the same message direction), so they see exactly the same graph.
  - The GIN update is `MLP((1+ε)·v_i + AGG_j v_j)`. GAT is the standard attention form.
  - Neither has LIMINAL's pairwise message MLP over `(v_i, v_j, e_ij)` or its GRU update.
- **The transformer baselines** get the same slot states `V_0`, but full attention and no `E_0`.
  - Each slot's `V_0` already encodes its outgoing edges, because the destination name is in the fact's key field. So the information is there, but the structure is not given.
  - The critique asked for a transformer over fact tokens. A transformer over slots keeps the encoder and readout identical. A fact-token variant can be added if B7/B8 turn out to matter.
- **Untied models (B1–B3, B6, B7)** have a fixed depth: 8 GIN/GAT layers or 4 transformer layers.
  - They physically can't pass information further than their layer count. The 8-layer graph models, for example, can't propagate more than 8 hops.
  - They are expected to fail past that depth. That is part of the measurement: it shows whether weight tying is necessary.

## Plan, in two phases

### Phase A — build, verify, screen (1 seed, no test)

1. **Build** `src/models/baselines.py`, with processors behind a `model.processor` config switch (`liminal | gin | gat | slot_transformer`) plus `processor_tied` and `processor_layers`.
   - Each processor returns the same `info` keys (`V_final`, `V_steps`, `V_at_step`), so the probe, readout, OOD loader and evaluation all work unchanged.
2. **Tests**, written before any run:
   - permutation equivariance per processor;
   - for graph processors, no message crosses a missing edge (gradient check on a chain);
   - parameter counts within budget;
   - reach-probe compatibility;
   - changing T or slot count at inference for the tied models;
   - LIMINAL's behaviour is unchanged when `processor=liminal`, with outputs identical to the frozen model.
3. **Learning-rate sweep**, because LIMINAL's recipe was tuned over several stages:
   - LR ∈ {3e-4, 1e-3, 3e-3} on a 4k-question subset for 3 epochs, for each of B1–B8;
   - pick by valid select loss.
4. **Screening run:** each of B1–B8 on the full training split, seed 0, 6 epochs, at its chosen LR. No test.
5. **Evaluate** on valid, the in-degree-tied subset, the Stage 4 harder grid, the stress cells and the ablations. Untied models are evaluated only at their trained depth.
6. **Write `SUMMARY.md` (Phase A)** and report to the user. Phase B needs a separate OK.

### Phase B — replicate and score test (3 seeds)

- **Which models get seeds 1–2**, decided by rules set now rather than by looking at test:
  - B4 and B5 always (the aligned counterparts of LIMINAL);
  - B7 always (the no-edges reference);
  - any other baseline that, at seed 0, reaches valid 1.000 **and** ≥ 0.90 on any deep (≥ 10-hop) harder cell.
- **Official test** scored once per final run, for all 3 seeds.
- **Full grid and stress cells** on every seed, then the final `SUMMARY.md` with 3-seed mean ± sd and 95% CIs.

## Pre-registered predictions and how results will be read

| Prediction | If true | If false |
|---|---|---|
| B2, B4, B5 reach 500/500 on ProsQA test | ProsQA can't tell aligned processors apart (expected) | LIMINAL's processor matters even in-distribution |
| B4 extrapolates in depth about as well as L4d | Max + weight tying explains 4d | LIMINAL's message MLP or GRU contributes |
| B5 matches L4e (1.000 when T ≥ hops, to 48 hops) | Max + tying + probe explains 4e: **"LIMINAL ≈ an aligned GNN" on given-graph reachability** | LIMINAL adds something specific |
| Untied models fail beyond their layer count | Weight tying is necessary for depth extrapolation | — |
| B7 is below the graph models on deep cells | Given structure is worth a lot | Attention recovers the graph from `V_0` |

**Criterion for "LIMINAL adds something"** (from the review): it beats **every** baseline by more than the 95% CI (about ±0.03 near 0.9 at n = 300) on at least one harder cell family, on all 3 seeds. Otherwise the summary will say plainly that LIMINAL matches an aligned GNN on this task.

## Cost (CPU, this machine)

| Step | Estimate |
|---|---|
| Phase A build + tests | about 1 session of work |
| LR sweep (8 models × 3 LRs × ~6 min) | about 2.5 h |
| Screening (8 models × 6 epochs × ~8–10 min) | about 7 h |
| Screening evaluation (grid subset C + E + stress, ~15 min per model) | about 2 h |
| **Phase A total** | **about 11–12 h** (one overnight run) |
| Phase B (≈ 3–5 models × 2 more seeds × ~1 h, + evaluation) | about 8–12 h |

The cheaper option is to drop the LR sweep and use LIMINAL's LR (1e-3) for every model, which saves about 2.5 h. It also weakens the fairness argument, because LIMINAL's recipe was tuned and the baselines' would not be. I recommend keeping the sweep.

## Outputs

- `src/models/baselines.py`, `tests/test_baselines.py`
- `results/official/stage5_baselines/`:
  - run folders;
  - `lr_sweep.json` and `screening_ood_results.json`;
  - after Phase B, `stage5_ood_results.json`;
  - `SUMMARY.md` (what happened, decisions, why, results, next steps)
- Updated rows in `results/official/README.md`, `CLAUDE.md` and memory.

## Guardrails

- The test split isn't touched in Phase A. In Phase B it is scored once per final run (`--final-test`).
- The frozen model (`models/frozen/liminal-4e-reach-s1`) isn't modified. It is used only as a read-only reference, through `load_frozen`.
- Every run records its resolved config, seed and parameter count.
- The pre-registered predictions above are not edited after results come in. Deviations from this plan are listed in the summary with reasons.

## Limitations of the design

- The baselines share LIMINAL's encoder and readout, which already include the entity ↔ slot bijection. This compares **processors**, not whole systems. Removing the bijection is Stage 6.
- A small hyperparameter search can still favour whichever model happens to be easier to tune.
- 300 questions per harder cell gives about ±0.03–0.06 CIs, which can't separate small differences.
