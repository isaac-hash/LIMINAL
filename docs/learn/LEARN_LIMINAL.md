# Learn LIMINAL: a follow-through guide (2026)

You have a model that scores 500/500 on ProsQA and does exact 48-hop reachability. You also have a sense that you couldn't explain *why* to an investor, an endorser or a reviewer.

This guide fixes that. It follows one example through the code, from raw JSON to the final answer. Each section gives you:
- the file
- the few lines that matter
- **why** they're written that way
- an exercise you run yourself

By the end you should be able to whiteboard the whole model in five minutes and answer the hard questions in [§12](#12-the-questions-people-will-ask-you).

**How to use it.** Do one section a day, about 30–60 minutes each. Run every exercise and don't skip the "predict first" prompts: guessing before you run is where the learning happens. The labs only *read* the frozen model; nothing here trains or changes anything.

```bash
python docs/learn/liminal_lab.py example
```

---

## 1. The project structure (only the parts that matter today)

The repo has years of history (phase reports, the external workspace, activity gates). Ignore most of it. The live model touches about ten files:

```text
LIMINAL/
├── CLAUDE.md                        # the current truth: status table, protocol rules
├── hypothesis.md                    # your original idea (read it again after §11)
├── DATA/PROSQA/                     # official splits: train 17,886 / valid 300 / test 500
├── configs/experiments/
│   └── official_n32.yaml            # every setting of the official model, with comments
├── src/
│   ├── data/
│   │   ├── prosqa_official.py       # JSON -> facts, random local names e0..e31   (§3)
│   │   ├── dataset.py               # facts -> integer tensors, padding            (§3)
│   │   ├── prosqa_synth.py          # harder synthetic graphs (to 48 hops)         (§9)
│   │   └── prosqa_text.py           # Stage 6: the same graphs rendered as text    (§10)
│   ├── models/
│   │   ├── model.py                 # ReasoningModel: wires everything together    (§4–§7)
│   │   ├── encoder.py               # facts -> one vector per slot                 (§4)
│   │   ├── message_passing.py       # ONE reasoning step  <- the heart              (§6)
│   │   ├── latent_workspace.py      # loops that step T times                      (§6)
│   │   ├── decoder.py               # small MLP -> 2 logits                        (§7)
│   │   ├── baselines.py             # GIN / GAT / transformer yardsticks           (§9)
│   │   ├── text_model.py            # Stage 6A: learn the edges from text          (§10)
│   │   ├── text_model_6b.py         # Stage 6B: learn the entities too             (§10)
│   │   └── frozen.py                # load the frozen model safely                 (§2)
│   └── evaluation/ood.py            # change slots / steps at inference            (§8)
├── scripts/
│   ├── train_official.py            # the trainer (+ reverse_relation_facts)       (§3, §8)
│   ├── verify_ablations.py          # the "is it cheating?" checks                 (§9)
│   └── stage4_ood_eval.py           # the depth/size grid                          (§9)
├── models/frozen/liminal-4e-reach-s1/   # the frozen reference model (never train it)
├── results/official/*/SUMMARY.md    # one per stage: what was run, what happened, why
└── docs/learn/                      # this guide + liminal_lab.py
```

The whole forward pass is one chain:

```text
JSON example
  └─ prosqa_official.py ─► facts (subject, relation, object) + query
       └─ reverse_relation_facts ─► arrows point the way the signal will flow
            └─ encoder.py ─► V_0: 32 slots × 64 numbers           "the latent space"
            └─ model.py::_build_relation_edges ─► E_0: 32×32       "who may talk to whom"
                 └─ latent_workspace.py: repeat T times
                      message_passing.py: message → gate → max → GRU update
                 └─ model.py::_query_readout_vector ─► [root, opt0, opt1, diffs]
                      └─ decoder.py ─► "option 0" or "option 1"
```

Keep this diagram open. Every section below is one box.

---

## 2. The frozen model: your safe test subject

```python
# src/models/frozen.py
model, vocab, manifest = load_frozen("liminal-4e-reach-s1", num_slots=32, reasoning_steps=8)
```

What the loader does:
1. Checks the SHA-256 hash of every file against `MANIFEST.json`. If anyone changed a byte, it refuses to load.
2. Sets `requires_grad=False` on every weight.
3. Replaces `model.train()` with a function that raises an error.

**Why:** this is the model you'll show factories and endorsers. A demo has to be reproducible: the same file, the same answers, provably. That's also a selling point (§12).

`num_slots` and `reasoning_steps` are arguments because the model can be **resized at load time**. §8 explains why that's possible.

---

## 3. Data: from JSON to facts

Raw ProsQA example (abridged):

```json
{"question": "Every shumpus is a rempus. ... Tom is a terpus. ... Is Tom a lempus or scrompus?",
 "edges": [[0,2],[1,3],[2,5], ...], "root": 1, "target": 16, "neg_target": 13,
 "steps": ["Tom is a terpus.", "Every terpus is a brimpus.", "Every brimpus is a lempus."]}
```

`load_prosqa_official` turns it into a **record**:

```python
# src/data/prosqa_official.py (simplified)
perm = list(range(num_slots)); rng.shuffle(perm)           # random renaming, per example
names = [local_name(perm[node]) for node in range(num_nodes)]   # "Tom" -> "e7", ...
edges = [(names[s], names[d]) for s, d in ex["edges"]]
facts = _build_facts(edges, bidirectional)                  # 4 facts per edge
rng.shuffle(facts)                                           # order carries no information
facts.append({"type": "attribute", "entity": root, "key": "query_opt0", "op": opt0})
facts.append({"type": "attribute", "entity": root, "key": "query_opt1", "op": opt1})
```

Three design decisions, each fixing a way to cheat:

| Decision | What it prevents |
|---|---|
| Random local names `e0..e31`, re-drawn per example | Memorising "lempus is usually the answer" |
| Shuffled fact order | Using position in the list as a hint |
| Options in random order, 50/50 labels | Always answering "option 0" |

Then `reverse_relation_facts` (in `scripts/train_official.py`) swaps subject and object of every relation. **Why:** inside the model, a slot *receives* from the slots its edges point at. Without the swap, information would flow from children to parents and could never reach the options from the root. Stage 2 measured this: 52% valid without the swap, 99% with it.

Finally `dataset.py` turns each fact into five integers `[type, entity, key, value, op]` and pads the batch.

> **The leak story (know this).** An older loader, `load_prosqa_curriculum(dag_filtered=True)`, kept only the facts on the path to the answer. That *gives away* the answer, and the old 86–89% numbers came from it. Stage 0 caught it. Never use that loader. Telling this story well makes you look rigorous, not weak.

### Exercise 3

```bash
python docs/learn/liminal_lab.py example
```

Using only the printed `==>` edges, find a path from the root to one of the options **by hand**. That's the whole task the model solves. *(In the default example: e7 ==> e20 ==> e2 ==> e4.)* Note that the proof has 3 sentences and the path has 3 edges.

---

## 4. The encoder: facts become the latent space

```python
# src/models/encoder.py (simplified)
fact_repr    = cat([type_emb, entity_emb, key_emb, value_proj, op_emb])  # embed the 5 fields
fact_vectors = fact_mlp(fact_repr)                                      # -> 64 numbers per fact
slot_idx     = facts[..., 1] % num_slots       # encoder_routing: entity -> fact goes to its subject's slot
V_0          = scatter_mean(fact_vectors, slot_idx)                     # average facts per slot
V_0          = (V_0 - 0.96 * mean_of_active_slots) * active             # remove the shared "background"
```

- **A slot is a 64-number vector.** `V_0` has shape `[batch, 32, 64]`: 32 slots per example.
- **One entity, one slot.** A slot index is the entity's vocabulary id mod 32. The vocabulary pre-seeds `e0..e31` so this is a bijection: no two entities share a slot. (Note: the slot is *not* the number in the name. `e7` may live in slot 9. The lab handles this with `slot_of`.)
- **Why subtract the mean?** All entity slots start out similar (every entity is "a concept"). Removing the shared part leaves what's distinctive about each one.

**Link to your hypothesis:** this is "input → latent conceptual representation". The open question "what is a node?" is answered here *by design*: one node = one entity. Stage 6B is the first attempt to let the model decide that itself.

---

## 5. Edges: who may talk to whom

```python
# src/models/model.py::_build_relation_edges (simplified)
E_0[b, slot(subject), slot(object)] += 1        # one unit per relation fact
```

`E_0` is `[batch, 32, 32, 1]`. It's the adjacency matrix: a nonzero entry means a message is allowed along that pair. On the official track (`relation_edges: true`) the edges come **directly from the facts**. They aren't learned, and they don't change during reasoning.

**Be honest about this one.** Being given the true graph is the biggest reason 500/500 is easy, and why a plain BFS also scores 1.000. Stage 6 removes this gift (§10).

---

## 6. One reasoning step: the heart of LIMINAL

Each step does four things for every slot `i`:

```python
# src/models/message_passing.py (dense path, simplified)
m_ij   = msg_mlp(cat[v_i, v_j, e_ij])                 # 1. compose a message from sender j to receiver i
w_ij   = a * E_ij / (1 + E_ij)                        # 2. gate: exactly 0 if there's no edge
m_ij   = m_ij * w_ij
m_i    = max over neighbours j of m_ij               # 3. aggregate: the strongest message wins
v_i'   = GRUCell(m_i, v_i)                            # 4. update: blend the message into the slot
```

And the loop:

```python
# src/models/latent_workspace.py::_forward_graph (the parts that are on)
for t in range(T):
    V = message_passing_layer(V, E, A)
    V_steps.append(V)          # kept for the reach probe (§7)
```

Why each piece looks the way it does. These are the things to be able to defend:

1. **The gate `E/(1+E)`, not a sigmoid.** The docstring in `message_passing.py` explains it: with ~29 non-neighbours per slot, even a small sigmoid leak from each non-edge adds up to more than the real edges. `E/(1+E)` is *exactly* zero with no edge. Without gating at all, slots blur into each other (measured cosine similarity went from 0.635 to 0.986 after 4 steps).
2. **`max`, not `sum`.** This was the biggest finding of Stage 4:
   - `sum` adds messages, so the signal decays and mixes like diffusion, and it fails past 6–7 hops.
   - `max` keeps the strongest incoming signal, which acts like a logical OR: "reached if *any* neighbour is reached". That's exactly how reachability works, so it extrapolates to 48 hops.
3. **The same weights at every step.** One small network is applied T times. That's why T can change at inference (§8) and why the model stays tiny: the processor is about 38k parameters, the full model about 70k.
4. **GRUCell.** A standard gated update. The slot decides how much of the incoming message to absorb versus keep.

**Link to your hypothesis:** this loop *is* "interacting latent components reorganising until resolved", in its simplest form. `V_t → V_{t+1}` is built; `E_t` changing over time and `A_t` (activity) exist in the code but are **switched off** on this track (`external.enabled: false`, `activity.enabled: false` in the config).

### Exercise 6: watch the signal spread

```bash
python docs/learn/liminal_lab.py watch
```

**Predict first:** the proof has 3 hops. At which step should the target first light up? Then run it. You'll see:
- the set of reached nodes grows by one hop per step;
- the probe's view matches an exact BFS at every step (`= BFS? yes`);
- the target goes to 1.000 at step 3 while the wrong option stays at 0.000;
- after the path is complete, nothing changes. That's a stable, resolved state.

---

## 7. Readout and the reach probe

**Readout.** Only three slots matter for the answer:

```python
# src/models/model.py::_query_readout_vector
decoder_input = cat[h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1]   # 5 × 64 = 320 numbers
logits = decoder(decoder_input)                                                # -> 2 numbers
```

The differences let the decoder ask directly "does option 0 look like it got the root's signal?"

**The reach probe (Stage 4e).** One tiny linear layer, `reach_head: 64 → 1`, reads *every* slot after *every* step and predicts "has the root's signal reached this slot yet?". The labels come from a BFS over the input edges (`model.reach_targets`), never from the answer. Training adds that loss (`official.reach_weight=1.0`).

**Why it matters:** without it, the model reached ≥0.91 at 7–16 hops but was inconsistent at the extremes. With it: 1.000 everywhere T ≥ hops, to 48 hops, on all 3 seeds. **Be clear about what it is:** process supervision. The model is told what the intermediate states should be. Always say so when comparing with Coconut, which gets no such help.

---

## 8. Changing T and slots after training

Because every step uses the same weights, and the layer treats slots symmetrically (it's *equivariant*: renumbering slots just renumbers the output), you can:
- run **more steps** than in training (`set_reasoning_steps(model, T)`; `ModelConfig` is frozen, so don't assign to it directly);
- use **more slots** for bigger graphs (`load_frozen(..., num_slots=128)`, via `src/evaluation/ood.py::load_for_ood`).

The rule from Stage 4: use T ≥ number of hops. If you don't know the hops, use T = number of nodes. Stage 4e showed no drift even at T=128.

### Exercise 8: too few steps

```bash
python docs/learn/liminal_lab.py steps
```

**Predict first:** what's the accuracy on 4-hop questions with T=3? Then run it. Accuracy jumps to 1.00 exactly at T = hops. Below that it's **not** 0.5 but about 0.6–0.75, and the 6-hop row is 1.00 even at T=1. That's the **in-degree shortcut** leaking through: in official ProsQA, the correct option tends to have more incoming edges, so a model that can't see the path can still guess better than chance. That's why the protocol reports the in-degree-tied subset, and why `prosqa_synth.py` builds graphs where the options have equal in-degree. There, T < hops gives exactly 0.5.

---

## 9. How we know it isn't cheating

| Check | Expected | What it proves |
|---|---|---|
| Delete all edges | ≈ 0.5 | The answer comes from the graph, not from names or fact counts |
| Rewire edges randomly | ≈ 0.5 | It needs the *right* graph, not just *a* graph |
| Swap the two options | ≈ 0.0 | It really prefers one specific option, not a position |
| In-degree-tied subset | ≈ 1.0 | It doesn't rely on the in-degree shortcut |
| Synthetic graphs (`prosqa_synth.py`, `stage4_ood_eval.py` cells A–E) | 1.0 when T ≥ hops, to 48 hops / 128 nodes | It extrapolates beyond the training depth (≤ 6 hops) |
| Test split scored once (`final_test_checkpoint.py` refuses a second scoring) | n/a | No tuning on test |

### Exercise 9

```bash
python docs/learn/liminal_lab.py ablate
```

You should see 1.000 with edges and 0.500 without them.

**The baselines (Stage 5).** `src/models/baselines.py` swaps LIMINAL's processor for a GIN, a GAT or a slot transformer, at the same size and with the same inputs and readout. Result: tied GIN-max (one shared layer, max aggregation) **matches LIMINAL** (500/500 × 3). With the probe it equals Stage 4e for T ≥ 2H, and is exact at T = H on 2 of 3 seeds where LIMINAL is 3/3. **Learn to say this calmly:** on a given graph, LIMINAL ties a strong, well-understood architecture that was built for this, and LIMINAL was built from scratch. That's a reportable result. The open question is what LIMINAL adds when the graph is *not* given.

---

## 10. Stage 6: learning the graph from text

Here §5's gift is taken away. `src/models/text_model.py` (6A):

```text
sentences ─► token encoder (character trigrams + 2 transformer layers, per sentence)
          ─► relation scorer: p("x is a y") for each pair of mentions in a sentence
          ─► soft adjacency E = noisy-OR over sentences              <- edges are now LEARNED
slots V_0 ─► the same LIMINAL loop (or soft GIN-max, the control) ─► same readout
```

- **6A** (entities found by name, edges learned): with the probe (S1), LIMINAL learned the exact graph and scored 1.000 at T = H to 48 hops. Soft GIN-max on the same learned edges scored 0.45–0.95, and correcting GIN's edges didn't fix 24–48 hops. That's the **first single-seed result where LIMINAL beats the baseline**. It needs 3 seeds (Stage 6C) before you can claim it.
- **6B** (`text_model_6b.py`, in progress): the entities are learned too. The model has to decide which words are mentions and which mentions are the same entity (slot attention). This is exactly the "messy part numbers and aliases" problem a factory has, and it's where smoke tests are currently collapsing.

**Read next:** `results/official/stage6_learn_graph/SUMMARY.md`.

---

## 11. Your own graph: the factory bridge

```bash
python docs/learn/liminal_lab.py factory
```

The lab builds a toy bill of materials (`bolt_m6 → bracket → motor_mount → drive_unit → conveyor_A`, plus a coolant loop). It then asks the frozen model "is bolt_m6 part of conveyor_A or coolant_loop?". It answers correctly without ever having seen factory data, because the question is pure reachability.

**Study the code of `lab_factory`.** It shows the full input contract:
1. local names `e0..eN`;
2. four facts per edge, in the ProsQA *forward* form ("a is a b" = "a is used in b");
3. two query facts;
4. `reverse_relation_facts`.

When I first wrote this lab I skipped step 4 and the model gave the wrong answer. Direction conventions are the most common integration bug. That's a good lesson to keep for any real pilot.

**Modify it:** add `("bolt_m6", "pump")`, so the bolt is in both. What should the model say? Then ask about a part that's in neither (both options wrong). Notice the model *must* choose one of two. That's the "answers must be lists, not A-or-B" gap from the roadmap.

---

## 12. The questions people will ask you

Practise answering these out loud, in two sentences each.

1. **"Isn't this just BFS?"** On a given graph, yes: it learns to do BFS exactly, and a BFS also scores 1.000. The value is that it's *learned*, so it can work on a graph it extracted itself from messy text (Stage 6), where there's no clean graph to run BFS on.
2. **"How is it different from a GNN?"** It is a graph neural network in the broad sense, and a tuned GIN-max ties it on given graphs (Stage 5). On *learned* graphs from text it beat soft GIN-max in depth (6A, one seed so far).
3. **"Does it beat Coconut?"** Not a fair comparison yet: Coconut reads raw text with no graph given. Don't claim it. Stage 6 is the route to a fair comparison.
4. **"What's the reach probe — isn't that cheating?"** It's process supervision: labels from the input graph, never from the answer. It's reported as such, and the answer-only model (4d) still works without it.
5. **"How do you know there's no leak?"** Explain the leak you found and fixed, then the ablations table in §9.
6. **"Why is it so small?"** One shared step applied T times; capacity grows with steps, not parameters. It runs on a CPU, so it can run inside a factory's network.
7. **"What's the biggest risk?"** Entity resolution from messy text (6B). Say it before they do.

---

## 13. Key principles recap

1. **The latent space is the workspace.** Reasoning happens as slot vectors updating, not as text.
2. **One slot per entity; edges decide who talks to whom.** The gate makes non-edges exactly silent.
3. **`max` is OR.** That one choice is why depth extrapolates.
4. **One step, reused.** T is a dial you turn at inference: T ≥ hops, or T = nodes when unsure.
5. **Prove it isn't cheating.** Leak-free loader, ablations, tied subset, test-once.
6. **Ties with strong baselines are results; claims need three seeds.**

## A two-week learning plan

| Day | Do |
|---|---|
| 1 | §1–§2. Read `CLAUDE.md` and `hypothesis.md` side by side. |
| 2 | §3 + Exercise 3. Read `prosqa_official.py` top to bottom. |
| 3 | §4–§5. Read `encoder.py` and `model.py::_build_relation_edges`. |
| 4 | §6 + Exercise 6. Read `message_passing.py`, including the docstring. |
| 5 | §7. Read `model.py::reach_targets` and `reach_loss`. |
| 6 | §8 + Exercise 8. Read `results/official/stage4_harder/SUMMARY.md` (4a–4e). |
| 7 | Rest, or redraw the §1 diagram from memory. |
| 8 | §9 + Exercise 9. Read `stage5_baselines/SUMMARY.md` and `baselines.py`. |
| 9 | §10. Read `text_model.py` and `stage6_learn_graph/SUMMARY.md`. |
| 10 | §11. Change the factory lab: new parts, longer chains, 40 nodes (`num_slots=64`). |
| 11 | §12. Record yourself answering all seven questions. |
| 12 | Explain LIMINAL to someone non-technical in 3 minutes. Where did you hesitate? |
| 13–14 | Revisit the sections where you hesitated. Then read `text_model_6b.py`. |

**You're done when** you can draw §1's diagram from memory, explain why `max` beats `sum`, and answer §12 without notes.

## Glossary

- **Slot:** one 64-number vector in the latent space; one entity each.
- **Hop:** one edge on the path from the root to the answer.
- **T / reasoning steps:** how many times the message-passing step runs.
- **Message passing:** each slot gathers messages from its neighbours and updates itself.
- **Aggregation:** how incoming messages are combined (`sum` or `max`).
- **GRUCell:** a standard learned "blend old state with new input" update.
- **Equivariant:** renumbering the slots just renumbers the output; this lets the slot count change.
- **Ablation:** removing a part on purpose to check that the model needs it.
- **Process supervision:** training on intermediate steps (the reach probe), not just the final answer.
- **Shortcut:** a pattern that predicts the answer without real reasoning (e.g. in-degree).
- **Valid / test split:** valid is for choosing models; test is scored once, at the end.
