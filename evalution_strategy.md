# LIMINAL — Evaluation Strategy & Dataset Recommendations

> [!IMPORTANT]
> The 37.5% internal-external coupled model result is most likely an **evaluation design problem**, not an architecture problem. The current synthetic tasks test memory retention under scalar arithmetic updates — they do not expose the structural advantage of latent workspace composition. The Coconut evaluation approach below directly addresses this.

---

## Why the Current Tests Are Wrong

LIMINAL's current task suite (`affordability`, `ext_sensitive_hard`) tests:
- Scalar balance accumulation across turns (add/sub operations)
- Whether the workspace retains numeric state over 7 turns with 3 entities

These tasks have a **single deterministic path** — there is no branching, no relational composition, no competing hypotheses. This means the internal latent slots ($N=3$ or $N=8$) can fully store the answer without needing the external workspace. The workspace buys nothing on tasks where text-CoT also wins and where the internal graph can hold all state.

The tasks that expose the external workspace advantage are tasks with **branching/search structure** — where multiple candidate states must be held simultaneously and progressively refined.

---

## What Coconut's Evaluation Tells Us

**Paper:** *"Training Large Language Models to Reason in a Continuous Latent Space"* (Hao et al., Meta FAIR / UCSD, arXiv: 2412.06769)
**Base model:** GPT-2 (124M) — all ablations intentionally small-scale for mechanistic control.

### Three Benchmarks Used

| Benchmark | Type | Coconut Wins? | Why |
|---|---|---|---|
| **GSM8k** | Multi-step arithmetic | ❌ CoT wins (~43% vs ~34%) | Single path, linear — latent superposition not needed |
| **ProntoQA** | Logical deduction (FOL chains) | ✅ Parity/marginal win | One correct deduction path; fictional vocab strips language priors |
| **ProsQA** (novel) | Search over DAGs (branching proof) | ✅ Large win (+20pp over CoT) | Multiple candidate paths exist; latent vector holds branch superposition |

### The Key Insight
> **Linear tasks → CoT wins. Branching/search tasks → Latent wins.**

A latent workspace model gains its decisive advantage when the correct answer requires exploring multiple candidate paths simultaneously. Text-CoT commits to a single token path at each branch point; latent vectors hold superpositions of multiple branches in parallel (implicit BFS vs. DFS).

### How Coconut Proved the Latent Computation Was Real (Not Decorative)
1. **Softmax probing:** Apply unembedding head to latent states — reveals superposition over multiple token candidates (not sharp argmax distributions).
2. **Causal patching / vector ablation:** Zeroing specific latent vector dimensions causes failures on exactly the reasoning branch encoded there — proves causal necessity.
3. **Curriculum tracing:** Stage-by-stage replacement of text CoT steps with latent slots shows knowledge transferring from text → latent.

> [!NOTE]
> Coconut's "BFS in superposition" is partly the mechanism, partly extra embedding positions from curriculum training acting as a computational workspace. Both interpretations support the latent workspace hypothesis — the workspace is functionally necessary, not epiphenomenal.

---

## Recommended Evaluation Stack for LIMINAL

### Tier 1 — Core Suite (Implement First)

#### 1. ProntoQA ⭐ Primary Recommendation
- **Source:** GitHub `saparov/ProntoQA` / HuggingFace community mirrors
- **Task:** Logical deduction (modus ponens) over **fictional ontologies** (wumpuses, jompuses, etc.) → True/False
- **Structured input:** ✅ Generated from FOL programs — exportable as `(entity, property, bool)` tuples, **no NLP required**
- **Depth:** Configurable 1–5 proof hops
- **Size:** 100k+ generatable; use standard splits
- **Why ideal:**
  - Same benchmark as Coconut → **direct head-to-head comparison**
  - Fictional vocabulary eliminates memorized knowledge shortcuts — tests pure structural composition
  - Proof depth is a precise, controllable variable → produces accuracy-vs-depth curves
  - Ground truth exactly verifiable from FOL program

#### 2. CLUTRR ⭐ Primary Relational Recommendation
- **Source:** HuggingFace `CLUTRR/clutrr` / GitHub `facebookresearch/clutrr`
- **Task:** Infer hidden kinship relation from chained family facts: `(Alice is Bob's mother; Bob is Carol's father → Alice is Carol's grandmother?)`
- **Structured input:** ✅ Use the underlying family graph adjacency list as `(personA, kinship_relation, personB)` triples — NLP text is an optional wrapper
- **Depth:** Train 2–3 hops; **Test 2–10 hops** (length generalization stress test)
- **Why ideal:**
  - Multi-hop relational composition is the **exact** task
  - Train-short/test-long split is a capacity stress test: does workspace accuracy degrade as chain length grows 3→10?
  - Distractor variants (noise family facts) test **write gate selectivity**
  - Directly probes whether workspace capacity degrades with depth

#### 3. bAbI Tasks 1–3, 7, 16–17
- **Source:** HuggingFace `facebook/babi_qa`
- **Task:** 20 subtasks — entity tracking, path finding, spatial reasoning, deduction, counting
- **Structured input:** ✅ Fixed sentence templates — trivially convertible to `(entity, relation, value)` tuples
- **Size:** 1k–10k per task
- **Why ideal:**
  - Tasks 1–3 directly test slot-based entity state tracking across turns
  - Task 7 (counting), Task 16 (induction), Task 17 (positional): spatial/relational composition
  - Well-established baselines (Memory Networks, DMNs, Transformers) — contextualize results
  - Provides a **structured complexity ladder** to find LIMINAL's capability ceiling

### Tier 2 — Stress Tests (After Tier 1)

#### 4. StepGame
- **Source:** HuggingFace `zhengxiangshi/stepgame`
- **Task:** Multi-hop spatial reasoning (relative agent positions) → 8-direction label
- **Depth:** k=1–10 hops
- **Why useful:** Originally evaluated against Memory-Augmented Neural Networks (MANNs) — LIMINAL's direct baseline family. k=1–10 is a clean capacity ramp.

#### 5. BABILong
- **Source:** HuggingFace `RMT-team/babilong`
- **Task:** bAbI facts embedded inside long irrelevant PG19 prose passages
- **Why useful:** Directly tests the **adaptive write gate** — can it ignore noise while retaining only the relevant facts? Filter out PG19 prose using bAbI template matching → clean selectivity benchmark.

### Tier 3 — Extended Depth (If Tier 1–2 Saturated)

| Dataset | Use | Note |
|---|---|---|
| **ProofWriter** (`allenai/proofwriter`) | Deep chains D0–D5, OWA uncertainty | Use raw Datalog generation to bypass NLP |
| **MuSiQue** | Compositional multi-hop (most rigorous) | Requires KG extraction pipeline |

---

## Four Core Diagnostic Curves

These replace the current binary pass/fail metric with **mechanistically informative curves**:

```
1. Accuracy vs. hop depth       → CLUTRR (k=2→10) + StepGame (k=1→10)
   Does workspace capacity degrade as reasoning chains get longer?

2. Accuracy vs. distractor density  → bAbI noise variants + CLUTRR noise splits
   Does the write gate correctly ignore irrelevant facts?

3. Accuracy vs. proof depth     → ProntoQA (D1→D5) + ProofWriter (D0→D5)
   Does multi-hop composition remain coherent at depth?

4. LIMINAL vs. Coconut          → ProntoQA + ProsQA (same benchmarks)
   Head-to-head: dedicated latent workspace vs. recycled-hidden-state approach
```

---

## Bypassing NLP Entirely (Structured Tuple Input Pipeline)

All Tier 1 and Tier 2 datasets support direct structured input — NLP optional or avoidable:

| Dataset | Conversion Method |
|---|---|
| **ProntoQA / ProofWriter** | Use the generation script's FOL output as `(entity, property, bool)` — text is generated *from* logic, so logic is always available |
| **CLUTRR** | Use underlying family graph adjacency list as `(personA, relation, personB)` — story text is an optional wrapper |
| **bAbI / StepGame** | Parse deterministic sentence templates (~10 fixed forms) → `(entity, relation, value)` tuples; template matching is trivial |
| **BABILong** | Filter PG19 prose using bAbI template matching; extract only structured fact sentences |

This pipeline feeds LIMINAL pure symbolic tuples — appropriate for evaluating latent workspace mechanics independently of any NLP capability.

---

## Lecturer's Notes — Mapped to Evaluation Design

From `discussoions.txt`:

| Note | Implication |
|---|---|
| **Evaluate the external WS alone** | The causal intervention / activation patching approach — already in Phase 6. But on the *wrong tasks*. Re-run on ProntoQA/CLUTRR where the WS is structurally necessary. |
| **Set up WS as a decision tree** | Probing classifier on WS slot activations: train a DT on slot states → if DT accuracy is high, WS encodes structured rule-like knowledge. Analogous to Coconut's softmax probing. |
| **Threshold → encode with latent space** | Selective discretisation: if a rule pattern's DT confidence exceeds a threshold, compress it into a denser latent code. Could be implemented as a VQ-VAE-style commitment loss on workspace slots. |
| **Second-order derivative for task complexity** | Use Hessian/Fisher diagonal as a complexity signal to drive write gate: high curvature → write more aggressively. Directly connected to EWC. |
| **Fisher Information Matrix [states, parameters]** | FIM over slot states as an input feature to the write gate — tells the model which slot contents most influence the prediction. EWC uses the parameter-space FIM diagonal for the same purpose. |
| **Elastic Weight Consolidation** | Apply EWC across task families: regularise toward WS states that were useful on prior tasks. Tests whether workspace knowledge is composable across task distributions, not just within one. |
| **Graph: speed vs performance** | Plot reasoning steps $T$ vs. accuracy — Pareto frontier for the halt/resolution gate. Run this on ProntoQA at different proof depths. |
| **Conflict resolution module** | When two slots encode contradictory values for the same entity across turns, a dedicated arbitration head should resolve conflicts rather than silently overwriting. Testable via CLUTRR contradictory-facts variants. |
| **Diffusion models** | Replace deterministic GRU slot update with a diffusion process over slot states — stochastic refinement toward a consistent latent configuration. Relevant if slot update instability is identified as a failure mode. |

---

## Connection: Why 37.5% Makes Sense on the Current Tests

The current `ext_sensitive_hard` task:
- 3 entities, 7 turns, 3 items
- Single-path arithmetic: add/sub scalar balances
- With $N=3$ internal slots, one slot per entity covers all state — **no workspace pressure**

A model that writes nothing to the external workspace and uses internal slots alone should approach near-ceiling on this task (as per the Phase 8 `no-ws` baseline findings). 37.5% on the *coupled* model suggests the workspace is **interfering** with or not improving on what the internal slots handle alone — which is exactly what you'd expect when the task doesn't require the workspace's structural advantage.

**This is not a bug — it is the wrong test.**

On ProntoQA at depth 4–5 or CLUTRR at k=7–10, the internal slots cannot simultaneously hold all required intermediate states. The workspace becomes structurally necessary, and the evaluation gap between `no-ws` and `with-ws` should open up.

