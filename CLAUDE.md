# LIMINAL — notes for Claude

LIMINAL is a research model that does multi-step reasoning **inside a latent graph** rather than in chain-of-thought tokens. The original goal was to **at least match Meta's Coconut (~97%) on ProsQA**. Since the [Stages 0–4 review](results/official/review_stage0-4/SUMMARY.md), the working claim is narrower: *given the graph, LIMINAL learns exact, depth-extrapolating reachability.* The open question is what it adds beyond an aligned GNN, and whether that survives when the graph must be learned from text. **Research aim (from the user, 2026-11-15):** develop and test LIMINAL and compare it with established architectures (GIN, GAT, transformers, Coconut). LIMINAL stays the model under study. A tie with a vetted baseline is a valid, reportable result; beating them is the goal. **Never recommend replacing LIMINAL with a baseline.** **Never present 500/500 as matching Coconut:** BFS over the given facts also scores 1.000. The README describes older phases (affordability tasks, activity gates, external workspace). The live work is the **official ProsQA track** in `results/official/`.

## How the model works (official track)

Config: `configs/experiments/official_n32.yaml`. Trainer: `scripts/train_official.py`. Model: `src/models/model.py` (`ReasoningModel`).

1. **Input = parsed facts, not text.** `src/data/prosqa_official.py::load_prosqa_official` turns each ProsQA example into relation facts `(subject, relation, object)`, plus a query: the root entity and two options. Each example's node names are randomly renamed to local names `e0..e31`, so names carry no task information.
   - `relation_direction: reversed` swaps subject/object so messages flow from the root to its descendants.
   - `bidirectional: false` keeps edge direction recoverable.
2. **Slots.** There are 32 latent slots of 64 dims. The encoder (`src/models/encoder.py`, `encoder_routing: entity`) writes each entity's facts into its own slot (`entity_id % 32`, a bijection).
3. **Edges.** `relation_edges: true` builds the adjacency `E_0` directly from the relation facts (`_build_relation_edges`).
4. **Reasoning = T steps of message passing** (`src/models/message_passing.py`, looped in `src/models/latent_workspace.py`).
   - Each step: message MLP φ(v_i, v_j, e_ij), then edge gating `w_ij = a·E/(1+E)`, so messages flow only along real edges, then aggregation, then a GRUCell update.
   - The same weights are used at every step, and the layer is equivariant in the number of slots. So **T and the slot count can be changed at inference** (`src/evaluation/ood.py::load_for_ood`).
   - `aggregation: sum` (the default) behaves like decaying diffusion and fails past ~6–7 hops. `aggregation: max` acts like an OR over paths, i.e. reachability, and extrapolates to 16+ hops. This is the Stage 4c recipe.
5. **Readout.** `query_readout: true` decodes `[root, opt0, opt1, root−opt0, root−opt1]` slot states (`_query_readout_vector`), and a small decoder picks one of the 2 options.
6. **Disabled on this track:** the external workspace, activity gates and ACT/resolution halting (`enabled: false`). The model has about 70k parameters and trains on CPU at ~9 min/epoch.

## Protocol rules (do not break)

- Use the official splits in `DATA/PROSQA`: train 17,886 / valid 300 / test 500. **Select models on valid only.** Score **test once per final run** (`--final-test`, or `scripts/final_test_checkpoint.py`, which refuses a second scoring).
- Never use `load_prosqa_curriculum(dag_filtered=True)`. It leaks the answer, so the old 86–89% results are invalid.
- Always report ablations (`scripts/verify_ablations.py`): no edges ≈0.5, rewired ≈0.5, options swapped ≈0. Also report the in-degree-tied subset, because an in-degree shortcut alone gets ~67%.
- Every stage or iteration gets a detailed `SUMMARY.md` plus a row in `results/official/README.md`.
- Get the user's OK before multi-hour runs. Don't commit unless asked.

## Status (2026-11-16, after Stage 6B)

| Stage | Result | Summary file |
|---|---|---|
| 3 | Sum aggregation, 3 seeds: official test **500/500 each** | `results/official/stage3_full_runs/SUMMARY.md` |
| 4a | Sum model generalises in size (to 128 nodes), not in depth (fails past 6–7 hops) | `results/official/stage4_harder/SUMMARY.md` |
| 4b | Hop-split and random-T training: modest gains | same file |
| 4c | `max` + random T 4–24 + NLL tie-break: extrapolates in depth (seed 0) | same file |
| 4d | 3 seeds: official test **500/500 each**; 7–16 hops ≥0.91 on every seed at T=3H; T=2H holds only for seed 0 past 12 hops; 24 hops 0.79–0.89 | same file |
| 4e | + reachability probe (`model.reach_probe`, `official.reach_weight=1.0`): 3 seeds, official test **500/500 each**; 1.000 on every harder cell with T ≥ hops (to 48 hops / 128 nodes), chance when T < hops, no drift at T=128. Current best recipe (`results/official/stage4_harder/run_4e_full.sh`) | same file |
| 5 | Size-matched baselines (`src/models/baselines.py`, `model.processor=gin|gat|slot_transformer`). Tied GIN-max: test **500/500 × 3** with and without the probe. Without the probe it beats LIMINAL 4d in depth (≥0.99 at 2H/3H to 24 hops, every seed). With the probe it = 4e for T ≥ 2H; exact at T = H on 2/3 seeds (4e 3/3). Untied models fail past their depth; edge-free transformer only a shortcut. **Criterion not met: LIMINAL ≈ aligned GNN on given-graph reachability** | `results/official/stage5_baselines/SUMMARY.md` |
| 6A | Text track (`src/models/text_model.py`, `scripts/train_text.py`), entities by name, edges learned, T2, seed 0: gate passed. LIMINAL S0 valid 1.000 (edge F1 0.989); **S1: exact graph + 1.000 at T = H to 48 hops/128 nodes vs soft GIN-max 0.45–0.95** (correcting GIN's edges does not fix 24–48 hops); S2 hurts unseen templates; S0 at LR 0.003 collapsed in 2/3 runs (both processors). Single seed | `results/official/stage6_learn_graph/SUMMARY.md` |
| 6B | Text track with **entities, edges and query roles all learned** (`src/models/text_model_6b.py`, `--entities learned`), T2, S1, seed 0: gate passed by both (LIMINAL valid 0.997, edge F1 0.94; soft GIN-max 1.000, edge F1 0.995). **The 6A depth gap did not survive:** past 6 hops both are at chance at T = H. S0 finds only the in-degree shortcut. **Stage 6 closed under the user's rule: LIMINAL ties an aligned GNN, from text as well; no 6C** | `results/official/stage6_learn_graph/SUMMARY.md` |
| 7.0 + 7A | Paged reachability (`src/data/prosqa_paged.py`, `src/models/keyed_store.py`, `src/models/paged_model.py`, `scripts/train_paged.py`), seed 0: data checks pass; **workspace gate passed** with a scripted write-every-slot policy and exact key lookup (cross-page valid 1.000, exact at 32 pages after training on 2–4; empty / other / wrong-payload store → chance; pivot swap flips 100%; no-store model at chance). W0 works as well as W1; soft GIN-max ties except depth 12 at T = H. Activity gate, halting, persistence and a bounded store are not exercised yet (7B) | `results/official/stage7_workspace/SUMMARY.md` |
| 7B | Budgeted write + halting (`src/models/budgeted_model.py`, `scripts/train_budgeted.py`, `scripts/stage7b_eval.py`), seed 0, R = 4 records, step budget 1.25x oracle, **exit cue added to the task**: full system (W2, process labels) valid 0.999, K8 0.991, K16 0.942 (ceiling 0.956), K32 chain 0.993, depth 12 0.947; W0/W1 fail (write-gate precision 0.2): the write policy needs labels; halting needed under the budget; B1 GIN-max ties; B2 one-page carry loses on K8/K16, ties on the K32 chain. Gate mostly met (K16 0.942 < 0.95) | `results/official/stage7_workspace/SUMMARY.md` |
| 7C+7D | Fetch mode, 3-seed final scoring, baselines, depth sweep | `results/official/stage7_workspace/SUMMARY.md` (7C, 7D.1-7D.4). Test (3 seeds): LIMINAL W2 = GIN-max on standard/K8/K16/K32 chain (0.999/0.981/0.939/0.997 vs 0.999/0.980/0.940/0.996); depth 12 0.970 vs 0.841; dev 10-seed sweep at H = 12-13: 0.923/0.875 vs 0.810/0.625, tie to H = 9. U (no store, merged graph) 1.000; aided transformer 0.928 standard, chance at H12; answers-only EntNet/GRU/transformer at chance (not like-for-like) |
| 7E | Ablation of the 7D depth lead (10 seeds dev; hybrids on seeds 0,1,2,6,7): with oracle step counts the LIMINAL–GIN gap at H13 falls +0.250 → +0.075; at 24 fixed steps GIN-max degrades on some seeds. Hybrid processors (GRU update or pairwise message) are stable to overshoot and tie LIMINAL at 0.998 with oracle steps. **Lead = halting + step-overshoot stability, not better reachability** | `results/official/stage7_workspace/SUMMARY.md` (7E) |
| 6C | Text track diagnosis + fix attempt (seed 0): failures are entity-binding merges plus leaked soft edges; θ0.7 + straight-through hard edges + T 4–48: valid 1.000 at epoch 0 (soft), ST epochs hurt LIMINAL (0.63–0.73), deep cells (14/24/48 hops) at chance for both. Negative; Stage 6 stays closed | `results/official/stage6_learn_graph/SUMMARY.md` (6C) |

Harder synthetic graphs come from `src/data/prosqa_synth.py`. Option in-degrees are equal, so the in-degree shortcut is removed. The evaluation grid is `scripts/stage4_ood_eval.py` (cells A–E).

**Open problems:**
- Stage 4 depth/drift/step-rate problems are closed by 4e; the probe is process supervision (labels from the input graph) and must be reported as such;
- the main remaining caveat is input format: facts are pre-parsed, while Coconut reads text.

**Next:** Stage 6 is closed (user's rule, 2026-11-16). Stage 7 is done through 7D (2026-11-17): 7C fetch (partial: K16 0.887, K32 chain 0.853), 7D 3 seeds with test scored once (18 runs, locks in each run dir), 10-seed depth sweep, baselines. **Stage 8 (Coconut comparison)** needs the user's decisions (GPU, input contract, Coconut variants): see `results/official/stage8_coconut/PROPOSAL.md`.

## Model copies (2026-11-14)

- `models/frozen/liminal-4e-reach-s1/`: **frozen** Stage 4e seed-1 model, used for knowledge-graph testing.
  - Load it only with `src.models.frozen.load_frozen(name, num_slots=…, reasoning_steps=…)`. The loader checks every file's SHA-256 against `MANIFEST.json`, sets `requires_grad=False` and makes `train()` raise.
  - The files are read-only, and the weights are tracked in git (a `.gitignore` exception).
  - Never train, fine-tune or overwrite it. The input format is described under `input_contract` in the manifest.
- `models/dev/liminal-text-encoder/`: editable twin with the same weights at copy time, the starting point for Stage 6 (learn the graph from text). Provenance is in `ORIGIN.json`.
  - New runs go to `results/official/stage6_*/`.

## Commands

```bash
python -m pytest -q
python -u scripts/train_official.py --seed 0 --random-steps 4,24 --epochs 6 --set model.aggregation=max --set model.max_reasoning_steps=64 --set official.patience=3 --set official.nll_tie_rel=0.1 --run-name NAME --out-root results/official/stage4_harder
python scripts/stage4_ood_eval.py --runs RUN_DIR --tag TAG --cells ABCDE
python scripts/verify_ablations.py stage4_harder/RUN_DIR   # path relative to results/official/
```

## Gotchas

- `ModelConfig` is a frozen dataclass. Change T with `set_reasoning_steps(model, T)`, not by assignment.
- `edge_prior` is unused when `relation_edges` is true.
- `aggregation=max` requires `edge_gating`.
- This is Windows with Git Bash. Long jobs run in the background with logs in the run folder. A foreground command times out at 600 s.
