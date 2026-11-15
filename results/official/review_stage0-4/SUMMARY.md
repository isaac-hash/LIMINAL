# Review — Stages 0–4 of the Official ProsQA Track

**Date:** 2026-11-14
**Status:** Review complete. The plan is revised (see "Decisions taken" and "Next steps"). No new experiments were run for this review.
**Scope:** everything in `results/official/` up to and including Stage 4e (commit `210119b`), plus an external critique the user shared on 2026-11-14.

## Purpose

Stage 4e ended with 500/500 on the official ProsQA test for all 3 seeds, and exact answers on harder graphs up to 48 hops. Before building more, this review asks:
- what those results actually show;
- what they do not show;
- whether the comparison with Coconut is fair;
- what the project should do next.

The trigger was an external critique arguing that, with the current input format, the result is a learned BFS rather than evidence of reasoning. This document records the critique, the evidence for and against each point, the decisions taken and the revised plan.

---

## 1. What happened, stage by stage

| Stage | What was done | Key decision | Why | Result |
|---|---|---|---|---|
| **0 — Leakage audit** | Read-only audit of the old ProsQA pipeline behind the 86–89% numbers | Throw out all earlier filtered results. Use the official splits, unfiltered. Select on valid only and score test once | `dag_filtered=True` removed the negative option from every relation fact, so "pick the option that has edges" scored 100%. 16 slots were also fewer than the 28 nodes in the largest graph | The old 89% was on leaky input |
| **1 — Leak-free data + eval** | Official loader with local entity names `e0..e31`, one slot per entity, leakage probes, BFS oracle, test-split lock | `bidirectional=false`; report the in-degree-tied subset | Reverse facts look identical to forward facts, so direction would be lost. An in-degree shortcut alone scores ~67% | Leak gone (probe 0.500). **Directed BFS over the forward facts scores 1.000 on every split** |
| **2 — Training pipeline** | 32 slots, 8 steps, external workspace off; smoke runs | `relation_direction: reversed` | A gradient check showed messages flowed child → parent, so the root never reached the options | Smoke: 99.0% valid (52% with the original direction). Ablations near chance |
| **3 — Full runs** | Full training on the official train split, 3 seeds, test scored once each | Sum aggregation, T = 8, answer-only cross-entropy | Simplest configuration that covers 6-hop proofs | **Test 500/500 on all 3 seeds.** The summary already noted that BFS also gets 100% |
| **4a — Harder evaluation** | Synthetic ProsQA-style generator with equal option in-degree; grid over hops, nodes and T | Test generalisation beyond the official range | ProsQA was saturated and could no longer tell models apart | Size generalises (to 128 nodes). Depth fails past 6–7 hops, and more steps hurt |
| **4b — Training changes** | Hop-split training; random T during training | Diagnose before redesigning | Separate data effects from architecture effects | Random T helps at 7 hops only |
| **4c — Max aggregation** | `aggregation=max` + random T 4–24 + NLL tie-break | Match the aggregation to reachability (an OR over paths) | Sum aggregation behaves like decaying diffusion | Seed 0: 7–16 hops at 96–100% (T = 2H) |
| **4d — 3 seeds of 4c** | Seeds 1–2 + official test per seed | Replicate before claiming | Single-seed results are not results | Test 500/500 × 3. **The seed-0 T = 2H claim did not replicate** (seeds 1–2: 0.34–0.65 from 14 hops) and was withdrawn. T = 3H holds ≥ 0.91 for 7–16 hops on every seed |
| **4e — Reachability probe** | Per-step BCE: "is this slot reachable from the root within t steps", labels from the input facts | Supervise the step rate directly | 4d showed the number of steps per hop varied by seed | Test 500/500 × 3. **1.000 on every harder cell with T ≥ hops (to 48 hops / 128 nodes)**, chance when T < hops, no drift at T = 128 |
| **Model copies** | Seed 1 of 4e frozen (`models/frozen/liminal-4e-reach-s1`) plus an editable twin | One copy for the user's knowledge-graph tests, one for development | The frozen reference must not change while development continues | Hash-checked, read-only, training disabled; outputs match the source checkpoint exactly |

Each stage's detailed record is in its own `SUMMARY.md` (links in [`../README.md`](../README.md)).

---

## 2. What the results show, and what they don't

### Supported by the evidence

1. **The pipeline is leak-free and the protocol is sound.**
   - Leakage probes are at chance, and the test split was scored once per final run.
   - Model selection was on valid only.
   - Ablations were clean in every run: no edges ≈ 0.5, rewired ≈ 0.5, swapped ≈ 0.
2. **A 70k-parameter weight-tied message-passing model learns directed reachability exactly when it is given the graph.**
   - It gets 500/500 on ProsQA test, on 3 seeds, in every configuration from Stage 3 onwards.
3. **Clean mechanistic findings:**
   - sum aggregation decays with depth;
   - max aggregation extrapolates;
   - T must be ≥ the number of hops, and below that accuracy is at chance;
   - step-level supervision fixes the propagation rate at one hop per step and removes long-T drift.
4. **Answer-only training (4d) partly extrapolates:** ≥ 0.91 at 7–16 hops with T = 3H, without any step supervision.

### Not supported (yet)

1. **"LIMINAL matches or beats Coconut."** The tasks differ.
   - LIMINAL gets the graph handed to it: parsed facts, a given entity-to-slot mapping, edges built from the facts, and messages gated to the edges.
   - Coconut (GPT-2) reads raw text and has to find all of that itself.
   - With the graph given, ProsQA reduces to reachability, and plain BFS scores 1.000 on it (Stage 1).
2. **"LIMINAL learned to reason."** The architecture already encodes most of BFS:
   - given edges;
   - entity ↔ slot bijection;
   - edge-gated messages;
   - max aggregation (a soft OR);
   - since 4e, a loss on the BFS frontier at every step.

   100% shows that the inductive bias fits the task. It does not show general reasoning.
3. **"LIMINAL adds something over standard graph networks."** No learned baseline has been run. Today the only reference point is BFS.
4. **Any further gain on ProsQA.** 500/500 three times is a ceiling: the benchmark can no longer measure improvement in this setup.

---

## 3. The external critique and our response

| # | Critique | Our assessment | Evidence |
|---|---|---|---|
| 1 | **The architecture already contains the answer.** Given edges, bijection, gating, max (OR) and the frontier probe together make BFS with learned parts | **Agree.** Even the Stage 3 sum model, with no max and no probe, scored 500/500, so the given structure alone is enough for ProsQA | Stage 3 test 500/500 × 3; Stage 1 BFS oracle 1.000 |
| 2 | **Stages 4c–4e rediscover known results:** algorithmic alignment, max aggregation for extrapolation, stepwise supervision of graph algorithms | **Agree.** These should have been cited in the Stage 4 summary. They are now cited here (References) and linked from it | Xu et al. 2020, 2021; Veličković et al. 2020; CLRS (Veličković et al. 2022) |
| 3 | **The Coconut comparison is not like for like.** The input format is most of the difficulty, not a caveat | **Agree.** Our docs called input format "the main remaining caveat"; it is better described as the main difference between the two tasks | Stage 3 "Comparison with Coconut" section |
| 4 | **No learned baselines.** A max-aggregation GNN (GIN/GAT) and a small transformer over fact tokens are needed | **Agree; this is the most important gap.** We expect an aligned GNN to reach 100% too, in which case the claim becomes "LIMINAL ≈ an aligned GNN" | Not yet measured |
| 5 | **ProsQA is saturated** for this setup | **Agree** | 500/500 in every run since Stage 3 |
| 6 | **"Stage 5 = add a text encoder" won't change this,** because ProsQA's text is templated and a parser for it is close to a regex | **Agree.** Stage 5 is reframed (Decision 3) | ProsQA statements follow fixed templates ("Every X is a Y") |

**Two points the critique doesn't cover:**
- **Stage 4d (answer-only, no probe) is the one result that isn't purely "given BFS".** It extrapolates partly (≥ 0.91 at 7–16 hops, T = 3H) without any step labels. The baselines will show whether this comes from max aggregation alone, which is likely, or from anything specific to LIMINAL.
- **Adaptive depth and long-T stability are open problems for chain-of-thought models.** These are a possible selling point, but only once the graph is no longer handed to the model.

### Consequence for the frozen model's knowledge-graph tests

The frozen model (`liminal-4e-reach-s1`) will do well on any knowledge-graph question that is really directed reachability. A good score there shows the learned BFS transfers to new graphs. It does not show reasoning. Questions that need relation composition, counting or negation fall outside what the model was trained for, so failures there are expected and informative.

---

## 4. Decisions taken

1. **Change the project's claim.**
   - Old: "LIMINAL competes with Coconut on ProsQA."
   - New working claim: "Given the graph, LIMINAL learns exact, depth-extrapolating reachability."
   - Open question: "What does LIMINAL add beyond an algorithmically aligned GNN, and does exactness survive when the graph must be learned from text?"
   - No document should present 500/500 as matching Coconut without the like-for-like caveat.
2. **Baselines come next (new Stage 5).** They are cheap and they decide how to read everything else.
3. **The text-encoder stage becomes "learn the graph" (new Stage 6).**
   - Remove the given edges and the entity ↔ slot bijection.
   - Use paraphrased and noisy text.
   - The previous Stage 5 plan is superseded.
4. **Add a benchmark where reachability isn't the whole task (new Stage 7).**
5. **Report the reach probe as process supervision** wherever 4e numbers are quoted, alongside the answer-only 4d numbers.
6. **Cite the relevant literature** in the stage summaries (References below).

---

## 5. Next steps

### Stage 5 — Learned baselines on the same fact inputs (next)

| Baseline | Variants |
|---|---|
| GIN | sum and max aggregation |
| GAT | — |
| Small transformer over fact tokens | no graph structure given |
| LIMINAL 4c/4e (for reference) | — |

Each graph baseline is run answer-only and with the same per-step reachability probe.

**Protocol (unchanged):**
- the same loader and input (parsed facts, local names);
- 3 seeds, selection on valid only, official test scored once per final run;
- the Stage 4 harder grid and stress cells;
- ablations;
- comparable parameter counts (~70k) and the same training budget.

**Criteria, set before running:**
- If an aligned GNN matches LIMINAL on test and on the harder grid, LIMINAL's contribution on given-graph reachability is **none beyond alignment**. The summary will say so.
- LIMINAL "adds something" only if it beats every baseline by more than the 95% CI on at least one harder cell family, on all 3 seeds.
- The transformer baseline measures how much the given graph structure is worth.

**Estimated cost:** a few hours of CPU time. A proposal with exact configs comes before any run.

### Stage 6 — Learn the graph (replaces "add a text encoder")

- Turn off `relation_edges` and the given entity ↔ slot mapping. Entities and edges must be inferred.
- Inputs: ProsQA text with paraphrased templates, distractor sentences and noise. Raw templated text alone isn't enough, because a learned parser for it is close to a regex.
- Measure whether exact depth extrapolation (the 4e harder grid) survives.
- Baselines: the Stage 5 models plus a small transformer with chain-of-thought on the same text. Coconut too, if it can be reproduced.
- Starting point: `models/dev/liminal-text-encoder/`. Runs go to `results/official/stage6_*/`.

### Stage 7 — Reasoning beyond reachability

Pick one benchmark where an OR over paths is not enough:
- **CLUTRR:** kinship composition. `src/data/clutrr_adapter.py` exists from earlier phases.
- **ProofWriter or ProntoQA:** rules with negation. `src/data/prontoqa_adapter.py` exists.
- **MetaQA:** multi-hop knowledge-graph QA.

Compare against the Stage 5/6 baselines and a transformer with chain-of-thought.

### What would count as a real result

LIMINAL beats both aligned-GNN and language-model baselines once the graph is not given (Stage 6), or on a task that isn't reachability (Stage 7), and keeps its depth extrapolation.

---

## 6. Limitations of this review

- It is a desk review of existing results. No new experiment tests any claim made here.
- The Coconut figures (~97%, ~77% for GPT-2 without CoT) are as reported in the Coconut paper. They have not been reproduced.
- The expectation that an aligned GNN reaches 100% is a prediction, to be tested in Stage 5.

## References

- Hao et al., 2024. *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut; introduces ProsQA).
- Xu et al., 2020. *What Can Neural Networks Reason About?* (algorithmic alignment).
- Xu et al., 2021. *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks* (max aggregation and extrapolation).
- Veličković et al., 2020. *Neural Execution of Graph Algorithms* (stepwise supervision of BFS and related algorithms).
- Veličković et al., 2022. *The CLRS Algorithmic Reasoning Benchmark*.
- Xu et al., 2019. *How Powerful are Graph Neural Networks?* (GIN).
- Veličković et al., 2018. *Graph Attention Networks* (GAT).
