# Stage 7 — Paged reachability: a task that needs the whole LIMINAL system (proposal)

**Status:** Draft, 2026-11-16. Nothing has been built or run. Each phase below needs the user's OK before it starts.

## 1. Why this stage

Stages 5 and 6 compared LIMINAL's **processor** with an aligned GNN on a problem that fits inside the latent graph. The result was a tie, with the graph given ([Stage 5](../stage5_baselines/SUMMARY.md)) and with it learned from text ([Stage 6](../stage6_learn_graph/SUMMARY.md)). On that problem a tie is the expected ceiling: a max-aggregation GNN solves reachability by construction.

Every part of LIMINAL that is not a GNN has been switched off on the official track: the external workspace, the activity gate, halting and persistence. Stage 7 turns them on, on a task where each one has a job that the others cannot do.

**The question:** can a bounded latent graph (32 slots) plus an external workspace answer exactly on graphs that are far too large for the latent graph, and does each LIMINAL component earn its place?

**What the earlier workspace results do and do not show.** `results/external_coupling/` reports a validated coupling (86.9% on 7 seeds). It does not count as evidence here, for three reasons found in its own files:
- it was trained and scored with `load_prosqa_curriculum(dag_filtered=True)`, the loader that leaks the answer (`scripts/run_validation_A.py` and the `run_external_coupling_*` scripts);
- records taken from a *different* proof left accuracy unchanged (87.2% against 86.0%), so the content of the records was not what the answer depended on;
- random writes scored the same as the model's own selection (87.6% against 86.4%), so the write policy was doing nothing.

Stage 7 keeps those three tests and makes them pass/fail criteria (§7).

**Why not CLUTRR, ProofWriter or MetaQA** (the review's Stage 7 list): they change the operation (composition, negation), but at 32 entities or fewer the whole problem still fits in the latent graph. They would test the processor again, not the integrated system. They stay available as a later stage.

**LIMINAL stays the model under study, whatever the outcome.** Results are read in the same three tiers as Stage 6: beats the baselines beyond the CI on all 3 seeds; ties them (a result in its own right); or is below them, with the gap and its likely cause feeding the next design iteration.

## 2. The task: paged reachability

A ProsQA-style question ("Is Tom an X or a Y?") over a taxonomy graph that is **split into pages**. One page fits in the latent graph; the whole graph does not.

- **Page:** a DAG of 12–24 class entities with the ProsQA structure (distractor branches, option in-degrees tied). It has 1–3 **entry portals** and 2–4 **exit portals**. Some exits are reachable from each entry and some are not, balanced so that degree does not predict which.
- **Episode:** K pages joined into a page-level DAG. An exit portal of one page is the same entity as an entry portal of a later page. Total entities are K × page size: 64 at K = 4, about 600 at K = 32. The latent graph has 32 slots throughout.
- **Query:** the root is attached to an entity in the first page. Both options sit in the same later page, at a **span** of s pages from the root. The wrong option is in a page the model does process, reachable only from an entry portal that the root does not reach. So within-page reasoning is always needed.
- **Entity identity:** every entity gets a random key vector per episode (16 dims). Slot order is re-shuffled on every page. Keys carry no task information and cannot be memorised; they only let a record be matched to the same entity later.
- **Input format:** parsed facts, as in Stages 3–5. Stage 6B showed that learned entities break depth for both processors; using text here would mix that failure with the workspace question.

**Two delivery modes:**

| Mode | How pages arrive | What it adds |
|---|---|---|
| **A — stream** | One page per turn, in topological order of the page DAG. Pages unrelated to the root arrive too. | The model must write what it has found (which portals the root reaches) and read it back when a later page mentions the same entity. |
| **B — paged store** | All pages sit in a page store, indexed by entry-portal key. Each turn the model chooses which page to fetch, under a fetch budget smaller than K. Follow-up questions about the same root come afterwards. | The model must choose what to look at next, decide when it is finished, and reuse earlier work. |

**Why a bounded latent graph at all?** The 32-slot limit is imposed. A 4e-style model with enough slots and all facts at once solves this task (4e is exact to 128 nodes), and that model is the **upper bound** in §5, not a baseline to beat. The claim under test is that the bounded system matches it, at a cost that grows with the number of pages (K) instead of with the square of the graph size, and on episodes longer than any it was trained on.

### Difficulty knobs and the evaluation grid

| Knob | Training range | Tested up to |
|---|---|---|
| Pages per episode, K | 2–4 | 8, 16, 32 |
| Span of the query, s | 0–3 | 16 |
| Depth inside a page, H | 1–8 | 16 |
| Memory pressure: reached portals still pending, against free slots and records | below and above 1 | 4× |
| Step budget across the episode (halting cells) | none | 1.25 × the steps an oracle needs |
| Fetch budget (mode B) | — | number of reachable pages + 1 |

Span 0 questions need no memory. They are the control: every memory ablation must leave them unchanged.

### Data checks, all required before any model run

1. **Streaming oracle** (BFS per page plus a set of reached portal keys) scores 1.000 on every cell.
2. **Memoryless oracle** (BFS per page, nothing carried) scores 1.000 at span 0 and chance at span ≥ 1.
3. **Capacity oracle:** with its memory capped below the number of pending reached portals, the streaming oracle fails at the rate the pressure knob predicts. This validates the knob.
4. **Leakage probes at chance** on every cell: option in-degree, portal count, page position, "option's page was visited", most recently mentioned entity, bag of facts.
5. **K = 1 is the Stage 4 task.** The generator at K = 1 reproduces `prosqa_synth` cells exactly.

## 3. What each component does on this task

| Component | Its job here | Cell built to need it | Predicted result when ablated |
|---|---|---|---|
| **Latent graph processor** (4e recipe: tied, max aggregation, edge gating, reach probe) | Reachability inside a page, from the reached entries to the exits and options | Every cell | No edges or rewired edges → chance |
| **External workspace: write and read** | Carries "the root reaches this portal" across pages, addressed by entity key | Span ≥ 1 with more pending portals than free slots | Chance at span ≥ 1; span 0 unchanged |
| **Activity gate** | Mode A: selects which slots are written when the record budget is smaller than a page. Mode B: selects which exit portal's page is fetched next. | Pressure cells; fetch-budget cells | Random selection at the same budget falls toward chance as pressure grows |
| **Halting** | Sets the number of steps per page (depth varies from 1 to 16) and, in mode B, when to stop fetching | Step-budget cells | A fixed step count at the same total budget fails on deep pages. With no budget: same accuracy, more compute. |
| **Persistence** | Mode A: keeps portal slots alive into the next page, saving a write and a read. Mode B: follow-up questions reuse what was already found. | Tight-record cells; follow-ups under a fetch budget | **Predicted small or zero loss in mode A when records are ample.** If so, it is reported as not needed there. |
| **Edge adapter** (edges that change during reasoning) | Optional: caches a page's entry → exit closure as shortcut edges for revisits | Mode B revisit cells | **Predicted not needed.** Reported either way. |

A component whose removal costs nothing on the cell built for it is reported as **not earning its place on this task** and stays off. That is a finding, not a failure of the stage.

## 4. Model changes

The existing modules cannot do this task as they stand. What has to change:

| Module | Today | Needed |
|---|---|---|
| `ReadController` (`src/models/reader.py`) | One query from the pooled latent state; the same read vector is added to every slot | **Per-slot read addressed by entity key**, so a slot gets the record of its own entity |
| `WriteController` (`src/models/externaliser.py`) | Writes the top-K slots by activity; payload only; LRU eviction | Records are **(key, payload)** pairs; a write for an entity that already has a record updates it; eviction stays LRU |
| `ExternalWorkspaceState` | Payload, type, mask, step | Adds the key tensor. The corruption helpers are kept and extended (§6). |
| Encoder | Slot = `entity_id % 32` | Page-local slot assignment in random order, plus a key channel used only for addressing |
| `SequentialReasoningModel` | Carries `V` and the workspace across turns | Reused as the turn loop; persistence must follow entity keys, because slot order changes between pages |
| Halting (`_forward_graph_adaptive`) | ACT over one forward pass | The same, per page, with the reach probe attached; mode B adds a stop-fetching decision |
| Page store (mode B only) | — | New: a lookup from entry-portal key to page facts. Scripted, like `relation_edges`. |

**What is scripted and what is learned.** Key matching is exact lookup on given keys, in the same way that `relation_edges` hands the model its adjacency. Learned: the processor, the record payload (what to store), the read injection (how a record changes a slot), the activity gate (what to write or fetch), the halt gate and the readout. The processor and readout are the 4e recipe unchanged.

**Starting point:** from scratch by default. A warm-start variant may copy the processor weights from `models/dev/liminal-text-encoder/`. **`models/frozen/liminal-4e-reach-s1/` is never trained.**

**Supervision levels (reported separately, never mixed):**

| Level | Training signal | Claim it supports |
|---|---|---|
| **W0** | Answers only (one per turn that has a question) | Strongest: the memory policy emerges from the answer signal |
| **W1** | W0 + per-step reach probe on the current page, as in 4e | Process supervision, labels from the input graph |
| **W2** | W1 + labels for the write selection (mode A) or the fetch choice (mode B) | Weakest: a taught memory policy |

Expectation: W0 fails. In 6B, answer-only training found only the in-degree shortcut, and the learned mention gate collapsed and had to be dropped. W1 is the level the claim is aimed at.

## 5. Baselines and reference points

| ID | Model | What it tells us |
|---|---|---|
| **U** | 4e recipe, all facts at once, slots = total entities | **Upper bound.** The target to match, not to beat. |
| **L** | LIMINAL per page, nothing carried | Lower bound: span 0 only |
| **B1** | Tied GIN-max with the same workspace, gates and halting (processor swap, as P-Gs in Stage 6) | Whether LIMINAL's processor matters inside the system. **Predicted tie**, from Stages 5 and 6. |
| **B2** | LIMINAL or GIN-max with persistence only, slot state enlarged to the same total number of stored floats | Whether an external store beats simply carrying more latent state |
| **B3** | Recurrent Entity Network (Henaff et al., 2017) over the fact stream, same memory size | An established key-addressed memory model without a graph processor |
| **B4** | GRU over fact tokens, parameter-matched | Plain recurrent memory |
| **B5** | Transformer over the whole episode's fact tokens, parameter-matched, no memory limit | Whether attention with everything in view does it |
| *(stretch)* | DNC (Graves et al., 2016); Coconut | Only if they run on CPU in reasonable time. If not run, the reason goes in the summary. |

An LR sweep (3 values) is run for every model family, as in Stages 5 and 6.

## 6. Evaluation

- **Accuracy** by span, K, depth and pressure, with the in-degree-tied condition holding in every cell.
- **Compute:** message-passing steps and pages fetched, against the oracle's minimum.
- **Standard ablations:** no edges ≈ 0.5, rewired ≈ 0.5, options swapped ≈ 0.
- **Workspace tests** (the three that the earlier validation failed or did not run, plus controls):

| Test | Expected |
|---|---|
| Empty the store before each read | Chance at span ≥ 1; span 0 unchanged |
| **Swap in the store of a different episode** | Chance at span ≥ 1 |
| **Replace the model's write selection with random selection at the same budget** | Falls as pressure grows |
| **Swap the record of the one portal the answer depends on with the record of an unreached portal** | The answer flips in ≥ 90% of cases |
| Shuffle record order | No change |
| Read off, write on; write off, read on | Chance at span ≥ 1 for both |
| Corrupt, then restore | Original predictions return |

- **Component ablations:** one per row of §3, on the cell built for that component.
- **No-regression check:** the final model at K = 1 on official ProsQA valid, and on official test once per final run. This is reported with the standing caveat that BFS over the given facts also scores 1.000.

## 7. Phases and go/no-go gates

| Phase | Content | Gate to continue | Rough CPU cost |
|---|---|---|---|
| **7.0** | Generator `src/data/prosqa_paged.py`, the oracles and probes of §2, tests | All five data checks pass | 1 session, < 1 h compute |
| **7A** | Mode A with a **scripted write policy** (write every reached slot) and ample records. Learned: payload, read injection, processor. W1, seed 0. | Span ≥ 1 valid ≥ 0.95 and all workspace tests of §6 pass. **If this fails, the workspace does not couple even when told what to write: stop and report.** | 4–6 h |
| **7B** | Mode A with **learned** write selection under a record budget, and learned halting under a step budget. W0 / W1 / W2, seed 0, plus B1 and B2. | Full system ≥ 0.95 on the pressure cells **and** above B2 beyond the CI | 10–15 h |
| **7C** | Mode B: learned fetch choice, stop decision, persistence for follow-ups, optional edge adapter. Seed 0. | Full system ≥ 0.95 within the fetch budget | 10–15 h |
| **7D** | 3 seeds of the best supervision level: full system, every component ablation, U, L, B1–B5; K, span and depth extrapolation; final test once | — | 40–60 h |

Each phase ends with a `SUMMARY.md` section and a report to the user before the next phase starts. Costs are rough and will be re-estimated from a timed smoke run in 7.0: one page costs about one Stage 4e forward pass, so a K = 4 episode is about four.

**Recommended first approval: 7.0 and 7A only.** Together they cost under a day and answer the question that has been open since the README's Phase 5: does the workspace couple at all on leak-free data?

## 8. Pre-registered predictions

| Prediction | If true | If false |
|---|---|---|
| 7A passes: with a scripted write policy the system is exact at span ≥ 1, and swapping in another episode's store drops it to chance | The read and write path works; the remaining question is the learned policy | The coupling itself is the problem. Stage 7 stops at 7A with that result. |
| Exactness holds to K = 32 when trained on K ≤ 4 | Paged reasoning extrapolates in episode length, as 4e does in depth | Errors compound per page; the per-page error rate is reported |
| W0 fails; W1 works for payload and read; the write and fetch policy needs W2 or a redesign | The memory policy needs process supervision, as the graph did | Answer-only learning is stronger than 6B suggested |
| B1 (GIN-max inside the same system) ties the full system | The processor is interchangeable; what Stage 7 tests is the system | **LIMINAL's processor adds something once memory is in the loop** |
| B2 (more latent state, no store) fails once pending portals exceed free slots | An external store is doing something latent state cannot | Persistence alone is enough; the workspace is not needed on this task |
| B3 and B4 fit short episodes but fail on within-page depth; B5 fails at large K | Graph processor and memory are both needed | A simpler established model does the task; reported as such |
| Persistence and the edge adapter cost nothing when removed | They do not earn their place here and stay off | They have a measurable role, reported with its size |

**Criteria, set before any run:**

- **"The workspace couples":** 7A's gate.
- **"Each component earns its place":** removing it loses more than the 95% CI on the cell built for it, on all 3 seeds. Stated per component; some are predicted to fail this.
- **"The bounded system matches the unbounded one":** full system within the CI of U on every cell U can run, on 3 seeds.
- **"LIMINAL adds something over established architectures":** the full system beats B2–B5 beyond the CI on the extrapolation cells, on all 3 seeds. Against B1 a tie is the expected and reportable result.

## 9. Guardrails

- Fixed generated splits with disjoint seeds for train, valid and test. **Selection on valid only. Test scored once per final run**, with the same refusal of a second scoring.
- `load_prosqa_curriculum(dag_filtered=True)` is never used.
- Data checks (§2) run before any model run, and again whenever the generator changes.
- The frozen model is never trained. The dev copy's `model.pt` is never overwritten.
- Every run records its resolved config, seed, mode, supervision level, budgets and parameter count.
- No long run without the user's OK; no commits unless asked.

## 10. Risks and limitations

- **The task is built to need these components.** A pass shows that the integrated system works and that its parts do the jobs they were designed for. It does not show that those parts are needed on tasks nobody constructed.
- **The 32-slot limit is imposed.** The honest comparison is against U, and the benefit is cost and episode length, not accuracy.
- **Key matching is given, not learned.** This is the workspace analogue of `relation_edges`, and it is the first thing a later stage would have to remove.
- **Learned discrete choices are the main technical risk.** The write gate, the fetch choice and halting are learned selections of the kind that collapsed in the first three 6B smokes (the mention gate and the role pointers). 7A (scripted policy) exists so that a policy failure is not confused with a coupling failure.
- **B1 will probably tie.** If so, the Stage 7 result is about the LIMINAL system, with the processor shown to be interchangeable for the third time.
- **Still reachability, still parsed facts.** No claim about Coconut follows; Coconut reads text and has no page limit.
- **One seed until 7D.** Phases 7A–7C are single-seed and are reported as such.

## 11. Outputs

- Code:
  - `src/data/prosqa_paged.py` (generator, oracles, probes);
  - key-addressed read and write in `src/models/reader.py` and `src/models/externaliser.py`, behind new config flags, so earlier stages run unchanged;
  - `src/models/paged_model.py` (turn loop, page store, budgets);
  - `scripts/train_paged.py`, `scripts/stage7_eval.py`;
  - tests: generator round trip and oracles, key-addressed read and write, the corruption helpers, slot-order invariance across pages, K = 1 equals the Stage 4 forward pass.
- Results: `results/official/stage7_workspace/` (runs, JSON results, a `SUMMARY.md` section per phase), plus rows in `results/official/README.md`, CLAUDE.md and memory.

## Open decisions for the user

1. **Scope of the first approval:** 7.0 and 7A only (recommended), or through 7B.
2. **Input format:** parsed facts (recommended, for the reason in §2) or the Stage 6 text front end.
3. **Memory baseline:** Recurrent Entity Network as B3 (recommended, cheap), or a DNC as well.

## References

- Graves et al., 2014, *Neural Turing Machines*; Graves et al., 2016, *Hybrid computing using a neural network with dynamic external memory* (DNC)
- Sukhbaatar et al., 2015, *End-To-End Memory Networks*
- Henaff et al., 2017, *Tracking the World State with Recurrent Entity Networks*
- Graves, 2016, *Adaptive Computation Time for Recurrent Neural Networks*; Banino et al., 2021, *PonderNet*
- Veličković et al., 2020, *Neural Execution of Graph Algorithms*; Veličković et al., 2022, *The CLRS Algorithmic Reasoning Benchmark*
- Xu et al., 2020, *What Can Neural Networks Reason About?*
- Hao et al., 2024, *Training LLMs to Reason in a Continuous Latent Space* (Coconut; ProsQA)
