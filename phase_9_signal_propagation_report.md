# Phase 9 — Signal Propagation: Corrections, Diagnosis, and Controlled Attribution

**Project**: LIMINAL — Adaptive Internal-External Latent Workspace
**Document**: Response to the Phase 8 ProsQA diagnostic report + new experimental results
**Date**: November 2026
**Status**: Three Phase-8 claims fail to reproduce; root cause localised; one-factor-at-a-time attribution complete

---

## 1. Summary

The Phase 8 report concluded that all three conditions are "behaviourally indistinguishable" at 51.8% with "Class 0 predicted for 100% of examples", and that the next step should be a controlled progression C → D → E (more slots, more dimensions, more steps, better warm-up).

Checking the checkpoints on disk against the reported numbers changes the diagnosis in three ways, and changes what the next experiment must be:

| # | Phase 8 claim | What the artifacts actually show |
| :-- | :--- | :--- |
| 1 | All conditions achieve **51.8%** | All three reach **48.0%** (240/500) |
| 2 | All conditions predict **Class 0** everywhere | All three predict **Class 1** everywhere |
| 3 | The failure is loss of *per-fact* information in 8 slots, so capacity is the issue | The failure is that the model's output is **independent of its input**. Capacity and reasoning depth provably cannot fix that. |

The single most important measurement in this document is not an accuracy number. It is:

> **`std(margin) across examples = 7.6 × 10⁻⁸` while `mean |margin| = 1.4 × 10⁻²`.**
> The logit margin varies by less than one part in 10⁵ across 500 completely different reasoning graphs. The network is not "predicting the majority class"; it is emitting a constant.

The experiment therefore did not demonstrate "three equivalent systems at the majority baseline". It demonstrated **one dead computation, three times**.

---

## 2. Reproduction of the Phase 8 numbers

All measurements below were produced by the new `scripts/diagnose_signal_propagation.py` and the existing `scripts/diagnose_workspace_intervention.py`, run against the checkpoints in `results/prosqa_cond_{A,B,E}`.

```
Stage      |  between-ex std |  within-ex std | SNR (lower better)
------------------------------------------------------------------------------
V_0        |       1.811e-04 |      7.909e-02 |              436.7
h_final    |       4.875e-06 |      7.111e-02 |            14588.6
logits     |       1.952e-07 |      1.014e-02 |            51966.5

accuracy                           |         48.00%
majority-class baseline            |         52.00%
distinct predicted classes         |              1
prediction counts                  | {'1': 500}
std(margin) across examples        |      7.557e-08
mean |margin|                      |      1.434e-02
input_dependence (0 = blind)       |      5.269e-06
effective rank of logits           |          1.060
BFS oracle accuracy                |        100.00%
```

(Command: `python scripts/diagnose_signal_propagation.py --checkpoint results/prosqa_cond_A`)

`between_example_std` is the signal; `within_example_std` is the scale of the representation. The ratio is the number of standard deviations of "noise" per unit of "signal". It is 437 at the encoder output and 52,000 at the logits.

### 2.1 Where the 51.8% / Class-0 numbers came from

`results/eval_prosqa_A/prosqa_test_ablation.json` reports per-depth accuracies of

| hops | 3 | 4 | 5 | 6 | overall |
| :-- | --: | --: | --: | --: | --: |
| accuracy | 47.5% | 55.8% | 52.2% | 58.3% | **52.0%** |

These are *exactly* the per-depth **class-0 prior** of the test split:

| hops | n | class 0 | class 1 | class-0 prior |
| :-- | --: | --: | --: | --: |
| 3 | 202 | 96 | 106 | 47.5% |
| 4 | 217 | 121 | 96 | 55.8% |
| 5 | 69 | 36 | 33 | 52.2% |
| 6 | 12 | 7 | 5 | 58.3% |
| total | 500 | 260 | 240 | 52.0% |

So that JSON was produced by a model that predicted class 0 everywhere — but the `best.pt` files now on disk predict class 1 everywhere (48.0%). The two are inconsistent, which is explained by §2.2.

This also corrects a secondary claim: "performance does not vary with hop depth" is not an independent finding. Accuracy *does* vary with depth in that JSON — it tracks the class prior at each depth, which is the signature of a constant predictor, not of a depth-insensitive reasoner.

### 2.2 A logging bug that produced the contradiction

`Trainer._write_metrics_csv` appends, and `metrics.csv` is never truncated between runs. `results/prosqa_cond_A/metrics.csv` therefore contains **two runs concatenated**: the first ten rows show `train_acc = 1.000, loss = 1.3e-06` (a smoke run on a tiny slice), the next ten show `train_acc = 0.503, loss = 0.6931` (the real ProsQA run). The header appears once, so the file is not a valid CSV either.

Everything downstream of that file — including the eval JSONs and the report's headline numbers — was computed at different times against different checkpoint states.

**Fixed**: `Trainer.train()` now deletes `metrics.csv` before starting, so one file = one run.

### 2.3 Data volume corrections

| Quantity | Phase 8 report | Measured |
| :--- | :--- | :--- |
| Facts per ProsQA example | ~382 | **255.4** (mean) |
| Relation (graph) facts per example | not reported | **71.8** (mean, 46–106) |
| Test set size | 500 | 500 ✓ |
| Train set size | not reported | 17,886 |

---

## 3. The data is not the problem

Before attributing the failure to architecture, the report should have excluded the data path. It can be excluded, decisively.

A breadth-first reachability oracle that reads **only the same `(type, entity, key, value, op)` tuples the model receives** — no raw text, no graph field — solves the task exactly:

```
Reachability oracle (data check)   |          value
decided examples                   |            500
ambiguous examples                 |              0
BFS oracle accuracy                |        100.00%
```

Every test example has exactly one of the two query options reachable from the root, and the adapter preserves both. Coverage of relation facts is 100% (35,840/35,840 have both endpoints in the vocabulary).

The input encoding provably contains the answer. **Any remaining failure is architectural.** This is the correct use of an oracle: it converts "the model can't do it" from an ambiguous statement into an architectural claim.


---

## 4. Why experiments C, D and E as specified cannot work

The proposed progression was C (32 slots, d=64), D (C + T=8), E (D + learned gate with warm-up).

Each target is defeated by an already-measured fact:

| Proposed fix | Why it cannot help |
| :--- | :--- |
| **C**: N 8→32, d 32→64 | The encoder *means* facts into slots. More slots change how many facts are averaged (~48 → ~8), but the between-example standard deviation of a pooled bag still shrinks with the average. Measured at N=32, d=32, positional routing: `between = 5.07e-04`, versus `1.68e-04` at N=8. A 3× improvement on a quantity that is already 437× too small. The signal is not "attenuated by capacity"; it is **averaged away**, and averaging is capacity-independent. |
| **D**: T 4→8 | Phase 8's own Test 3 already answers this: accuracy is 48.0% (and prediction sets identical) for T ∈ {2, 4, 6, 8, 12}. Propagating a constant through more steps produces a constant. The existing T=4 result makes D strictly redundant. |
| **E**: learned gate + warm-up | Warm-up removes gate *collapse*, but gate collapse is a symptom. Condition B is the counterfactual already run: the gate held fully open, writes forced every step, and the workspace still flipped **0/500** predictions. Opening the gate further cannot help when the writes are derived from a constant latent state. |

Confirmation that "more capacity + more reasoning" is not the lever — reproduced Phase 8 Test 1 on the trained Condition B model:

| Intervention | Accuracy | Flips (/500) | Mean \|ΔLogits\| |
| :--- | :---: | :---: | :---: |
| Clean | 48.0% | 0 | 0.000000 |
| Zeroed workspace | 48.0% | **0** | 0.000013 |
| Shuffled slots | 48.0% | **0** | 0.000104 |
| Gaussian noise | 48.0% | **0** | 0.000048 |
| Blocked read | 48.0% | **0** | 0.004079 |

Test 1 is correct and important. But its interpretation should be strengthened, not softened: an intervention with a 1.3 × 10⁻⁵ effect on the output is not evidence of "dilution" or "insufficient capacity". It is evidence that the read path is not part of the computation at all.

---

## 5. Three structural defects, isolated and fixed

Reading the pipeline against the numbers gives three defects that are each independently sufficient to make the task unsolvable. Each was implemented as an **opt-in** `ModelConfig` field, so the default path (and every existing checkpoint) is bit-identical to before.

### 5.1 `encoder_routing` — positional pooling of an unordered multiset

`Encoder` routed fact *i* into slot `i mod N`. The fact list is an unordered multiset, so slot contents are a function of list order, which carries no information. Every slot then converges to the dataset centroid.

Added: `encoder_routing ∈ {"positional", "entity", "key"}`, defaulting to `positional`. With `entity`, a fact lands in slot `entity_id mod N`, so a slot accumulates *everything stated about concept c* — including its outgoing edges, since the destination token is carried in the `key` field.

Measured effect on the trained Condition A encoder (N=8): `between_example_std` of V_0 rises from `1.811e-04` (SNR 437) to `1.062e-03` (SNR 74).

Identity routing also makes the encoding order-invariant (`test_identity_routing_is_invariant_to_fact_order`), which is the property a multiset encoder should have had.

Empty slots are reported via a new slot mask, surfaced as `info["A_0"]`, and passed to `LatentWorkspace` as the initial activity tensor so empty slots are excluded from message passing and from readout normalisation.

### 5.2 `relation_edges` — the input graph never reached message passing

`LatentWorkspace` initialises `E` from a **learned `edge_prior`** parameter, `[N, N, edge_dim]`, when no edge tensor is supplied. The relation facts that actually define the DAG were therefore only present as slot *content*; the message-passing layers had no adjacency. A "relational workspace" was running on a fixed random prior.

Added: `relation_edges: bool = False`. When set, `ReasoningModel._build_relation_edges` scatters each valid relation fact into `E_0[b, src_slot, dst_slot, 0]`, where `dst_slot` is resolved through a `key_id → entity_slot` lookup table derived from the vocabulary (coverage on ProsQA: 100%).

Measured effect (fresh init, N=8, invariant readout): `input_dependence` at the output rises from `5.8e-02` to `2.47e+00`.

### 5.3 `readout_mode` — permutation-invariant readout destroys slot identity

`InvariantReadout` returns the activity-weighted **mean over slots**. That is the right operation for an unordered set of slots. It is exactly the wrong operation for *concept-indexed* slots, because it makes the vector invariant to which concept is which: "slot for c4 is active" and "slot for c5 is active" produce the same pooled vector.

This is the decisive defect. Message passing also homogenises the slots — measured mean pairwise slot cosine on the trained fixed model: **0.635 at V_0**, **0.986 at V_final** — because `MessagePassingLayer` aggregates `messages.sum(dim=2)` over *all* senders, so edge features modulate message content but never gate *which* messages exist.

Added: `readout_mode ∈ {"invariant", "flatten"}`, defaulting to `invariant`. With `flatten`, the decoder consumes the concatenated final slot states, preserving slot identity.


---

## 6. Controlled attribution (one factor at a time)

To avoid the confound the Phase 8 report warned about, each change was tested in isolation under an identical budget: 500 training examples, batch 8, 20 epochs (1,260 optimizer steps), identical seed, CPU. The metric is **training** accuracy — a model that cannot fit 500 examples cannot be discussed in terms of generalisation.

| Run | N | d | routing | E₀ from facts | readout | train acc | train loss |
| :--- | --: | --: | :--- | :--- | :--- | --: | --: |
| Baseline (Phase 8 config) | 8 | 32 | positional | no | invariant | **0.520** | 0.6923 |
| V1 — structure only | 8 | 32 | entity | yes | flatten | 0.694 | 0.5514 |
| V2 — everything but readout | 32 | 64 | entity | yes | invariant | **0.520** | 0.6923 |
| V3 — structure + capacity | 32 | 64 | entity | yes | flatten | **0.812** | 0.4105 |

The baseline was also run at the original 192-step budget and produced 0.520 there too: the collapse is not a budget artefact.

**Reading the table:**

1. **The readout is the gate.** V2 has more slots, more dimensions, identity routing and a real adjacency — every remedy the Phase 8 report proposed for capacity — and it is *indistinguishable from the baseline* (0.520, loss 0.6923). Swapping only the readout (V3) moves the model from dead to 0.812. No amount of C or D can cross this barrier.
2. **The structural fixes revive learning on their own.** V1 keeps the original 8 slots and 32 dims and only changes routing, edges and readout: 0.520 → 0.694.
3. **Capacity helps, but only after the gate is open.** V1 → V3 gains 0.694 → 0.812 from N/d alone.
4. **None of this is generalisation.** The test split still sits at ~47–48% for every run in this table, because each was fitted on 500 examples. These runs measure *learnability*, not skill. That is the point: Phase 8 failed before it reached the generalisation question.

The same conclusion from the output side, via the signal diagnostic:

| Model | input_dependence | distinct classes predicted | effective rank of V_0 |
| :--- | --: | --: | --: |
| Condition A (Phase 8) | 5.27 × 10⁻⁶ | 1 | 6.37 |
| V3 (fixed structure) | **1.23 × 10⁰** | 2 | 50.65 |

A 233,000× increase in input dependence, and the encoder's between-example variation now spans 51 directions instead of 6.


---

## 7. Code changes

| File | Change |
| :--- | :--- |
| `src/utils/config.py` | `ModelConfig` gains `encoder_routing`, `relation_edges`, `readout_mode` (all defaulting to the previous behaviour). |
| `src/models/encoder.py` | Selectable slot routing (`positional` / `entity` / `key`); vectorised `scatter_add_` pooling replacing the per-slot Python loop (arithmetically identical for `positional`, verified by test); optional slot-occupancy mask. |
| `src/models/model.py` | Builds and forwards `E_0` from relation facts; forwards the slot mask as `A_0`; `flatten` readout; exposes `A_0`, `E_0`, `decoder_input` in `info`. |
| `src/models/decoder.py` | Optional `input_dim` so the decoder can consume concatenated slots. |
| `src/training/schedules.py` | **New.** `gumbel_tau_for_epoch`, `write_sparsity_lambda_for_epoch` — the schedule arithmetic shared by both trainers. |
| `src/training/trainer.py` | **Bug fix:** applies the Gumbel-τ annealing and the `write_sparsity_warmup_epochs` schedule. Those config fields were honoured only by `SequentialTrainer`; the benchmark path applied the full L1 penalty from epoch 0, which is the actual cause of Condition E's `ḡ → 1.4e-04` collapse that the Phase 8 report attributes to a "sparsity trap". Also truncates `metrics.csv` per run. |
| `src/training/sequential_trainer.py` | Refactored onto the shared schedule helpers (behaviour unchanged). |
| `scripts/diagnose_signal_propagation.py` | **New.** Between/within-example dispersion and effective rank at `V_0 → h_final → decoder_input → logits`, an `input_dependence` index, prediction distribution, and the BFS data oracle. |
| `scripts/train_benchmark.py` | Exposes `--reasoning_steps`, `--num_msg_layers`, `--external_slots`, `--record_dim`, `--encoder_routing`, `--relation_edges`, `--readout_mode`, `--write_sparsity_lambda`, `--write_sparsity_warmup_epochs`. |
| `tests/test_encoder_routing.py` | **New.** 15 tests: positional pooling is arithmetically identical to the old loop; identity routing is order-invariant; slot mask correctness; gradient flow for both routings; adjacency construction and fact-mask respect; `A_0`/`E_0` plumbing; schedule arithmetic; `Trainer` applies the schedules. |

Full suite: **156 passed, 10 skipped**, no regressions.


---

## 8. Revised recommendation

The Phase 8 report's sequencing was right — do not proceed to LLM integration — but the next experiment was aimed one layer too late. Slot count, latent width, reasoning depth and gate warm-up all act *downstream* of a representation that is already input-independent, and the measurements above show capacity changes cannot cross that barrier.

**The next controlled experiment is a readout/aggregation experiment, not a capacity experiment.**

1. **Minimum viable result.** `N=32, d=64, entity routing, relation edges, flatten readout`, trained on the full 17,886 examples, must fit the training set and beat the majority baseline on test. If it cannot fit the training set, stop and fix the computation rather than scaling it.
2. **Gate every run on the signal diagnostic.** No result should be reported without `input_dependence ≫ 10⁻²`. A run whose output does not move with its input has not produced an accuracy, and reporting one as a baseline ("51.8%, at the majority class") is misleading.
3. **Then attribute the readout result.** `flatten` is a blunt instrument: it removes permutation invariance rather than replacing it with the right invariance. The principled successor is a readout conditioned on the query — e.g. attention pooling with learned per-slot embeddings, or reading the two slots named by `query_opt0`/`query_opt1` — which should recover slot sensitivity at N·d ≫ 2048 without the parameter cost.
4. **Then fix message aggregation.** `MessagePassingLayer` sums over all senders, so the adjacency in `E` modulates message *content* but never gates *which* messages exist; measured slot cosine rises 0.635 → 0.986 within 4 steps. Edge-conditioned aggregation (mask or weight messages by `E`) is required before depth (T) can mean anything, and only after that does T become a legitimate variable to sweep.
5. **Condition B remains the most informative condition**, but its question must be re-asked once item 1 holds. Until the workspace receives a non-constant latent state, "0 prediction flips under zeroing" measures the absence of a computation, not the uselessness of external memory.
6. **CLUTRR stays a good next benchmark** for the four claims in §4 of the Phase 8 report, but it must not be used to adjudicate any of them until the model can fit its own training set on ProsQA. A benchmark that is easier to fit will mask the same defect.

The 48.0% result is not evidence that the LIMINAL thesis is wrong. It is evidence that this implementation never computed a function of its input — and that is a defect with a concrete, testable, now partly-fixed cause.

---

## 9. Appendix — reproducing this document

```bash
# 1. Signal diagnostic on the Phase 8 checkpoints
python scripts/diagnose_signal_propagation.py --checkpoint results/prosqa_cond_A

# 2. Causal interventions (reproduces Phase 8 Test 1)
python scripts/diagnose_workspace_intervention.py --checkpoint results/prosqa_cond_B

# 3. Architecture-only comparison (no checkpoint, fresh init, shared seed)
python scripts/diagnose_signal_propagation.py --config configs/base.yaml \
    --latent_slots 32 --encoder_routing entity --relation_edges

# 4. Attribution table from §6 (each run ~2 min on CPU)
python scripts/train_benchmark.py --dataset prosqa --data_dir DATA/PROSQA \
    --condition A --epochs 20 --batch_size 8 --max_train_samples 500 \
    --latent_slots 8 --latent_dim 32 \
    --out results/progression/fit_A2_pos_N8_d32

python scripts/train_benchmark.py --dataset prosqa --data_dir DATA/PROSQA \
    --condition A --epochs 20 --batch_size 8 --max_train_samples 500 \
    --latent_slots 32 --latent_dim 64 --encoder_routing entity \
    --relation_edges --readout_mode flatten \
    --out results/progression/fit_G2_entity_N32_d64_rel_flat

# 5. Tests
python -m pytest tests -q
```

### Stored artifacts

| Path | Contents |
| :--- | :--- |
| `results/diagnostics/condA_N8_{positional,entity,key}.json` | Signal statistics for the trained Condition A encoder under each routing. |
| `results/diagnostics/fresh_N{8,32}_{positional,entity}[_rel].json` | Architecture-only signal comparison at fresh init. |
| `results/diagnostics/fit_G2_signal.json` | Signal statistics for the fixed architecture. |
| `results/progression/fit_A2_pos_N8_d32/` | Baseline fit run (§6, row 1). |
| `results/progression/fit_V1_structure_only_N8_d32/` | Structure-only fit run (§6, row 2). |
| `results/progression/fit_V2_no_flatten/` | All-but-readout fit run (§6, row 3). |
| `results/progression/fit_G2_entity_N32_d64_rel_flat/` | Fixed architecture fit run (§6, row 4). |


---

## 10. Phase 9b — edge-conditioned aggregation and query-conditioned readout

§8 identified the two remaining structural defects. Both are now implemented and measured.

### 10.1 `edge_gating` — make the adjacency actually gate propagation

`MessagePassingLayer` previously aggregated `messages.sum(dim=2)` over **all** senders, so `E` modulated message *content* but never decided *whether* a message exists. Every message is now additionally scaled by

```
w_ij = a * E_ij / (1 + E_ij)        a = learnable, softplus-parameterised
```

`w_ij` is **exactly zero when no edge is asserted**, bounded in `[0, a)` however large `E` grows (a dynamic `EdgeAdapter` adds residual `tanh` terms each step), and differentiable in the edge strength.

A sigmoid gate (`sigmoid(4E − 2)`) was tried first and **rejected on measurement**: with a DAG in-degree of ~2–3 and ~29 non-neighbours, `sigmoid(−2) = 0.12` per absent edge sums to more total weight than `sigmoid(+2) = 0.88` per real edge, so propagation was never actually restricted to the graph. That version is kept in `results/progression/fit_V4_edge_gating` for comparison.

Verified by `test_edge_gate_has_no_leakage_without_edges`: an edge-free graph produces a *bit-exact* zero message aggregate.

### 10.2 `query_readout` — read the slots the question names

A multi-hop question is about three specific concepts. The adapter already emits them as facts:

```
{type: attribute, entity: <root>, key: "query_opt0", op: <option A>}
{type: attribute, entity: <root>, key: "query_opt1", op: <option B>}
```

The readout now gathers the root slot and both option slots (resolving the option tokens through an `op → entity_slot` lookup, mirroring `key_to_slot`) and feeds the decoder

```
[h_root, h_opt0, h_opt1, h_root − h_opt0, h_root − h_opt1]      (5·d)
```

This replaces the blunt `flatten` (N·d = 2048) with 5·d = 320 features that are the actual quantities the task is defined over. It requires identity routing and raises `ValueError` otherwise.

### 10.3 Results

Same budget as §6 (500 examples, batch 8, 20 epochs, seed 42). `val` is the 300-example validation split; the majority-class prior is 52.0%.

| Run | N | d | routing | E₀ | readout | edge gate | train acc | val acc |
| :--- | --: | --: | :--- | :--- | :--- | :--- | --: | --: |
| Baseline | 8 | 32 | positional | no | invariant | no | 0.520 | 0.520 |
| V1 structure only | 8 | 32 | entity | yes | flatten | no | 0.694 | 0.497 |
| V2 all but readout | 32 | 64 | entity | yes | invariant | no | **0.520** | 0.520 |
| V3 structure + capacity | 32 | 64 | entity | yes | flatten | no | **0.812** | 0.477 |
| V4-old sigmoid gate | 32 | 64 | entity | yes | flatten | sigmoid | 0.614 | 0.547 |
| V4b saturating mask | 32 | 64 | entity | yes | flatten | mask | 0.700 | 0.513 |
| V5 query readout | 32 | 64 | entity | yes | query | no | 0.732 | 0.493 |
| V6 query + mask | 32 | 64 | entity | yes | query | mask | 0.740 | **0.527** |

**V6 evaluated on the 500-example test split:**

```
accuracy                    54.20%      (majority baseline 52.00%)
distinct predicted classes      2       (both classes emitted)
input_dependence          1.44          (Condition A: 5.3e-6)
effective rank of V_0    25.84          (Condition A: 6.37)
BFS oracle accuracy     100.00%
```

### 10.4 What these numbers do and do not show

- **What is established.** The architecture can now produce a non-constant predictor whose output is a function of the input graph, that emits both classes, and that reaches 54.2% test accuracy — the first configuration in this project above the majority baseline. The three defects in §5 are real and their fixes are individually testable.
- **What is *not* established.** No configuration has demonstrated generalisation. Validation accuracy ranges 0.477–0.547 across the table; with 300 validation examples the standard error is ±2.9%, so every one of those numbers is within ~1σ of the 52.0% prior. V6's 54.2% test result is ~0.9σ above the prior. **These are not results yet; they are the first non-degenerate measurements.**
- **The trade-off is visible and points the right way.** Higher fit capacity (`flatten`, 0.812) comes with the *worst* validation accuracy (0.477), while constrained, graph-respecting configurations fit less (0.614–0.740) and validate better (0.513–0.547). That is the expected signature of a correct inductive bias, and it is the opposite of what the Phase 8 capacity-first plan would have produced.

### 10.5 Compute reality

Full-data training at `N=32` costs ~5–6 min/epoch on this CPU (~2 h for 20 epochs) and was stopped rather than guessed at. The cost is dominated by `MessagePassingLayer`: it materialises all `N² = 1024` slot pairs per example (32,768 pair-vectors per batch of 32) although a ProsQA graph asserts only ~72 edges — **a ~14× redundancy that `edge_gating` now makes removable**. Sparse edge-only message passing is therefore both an efficiency fix and the next architectural step, ahead of any further capacity work.

