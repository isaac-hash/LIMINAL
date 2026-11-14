# LIMINAL — notes for Claude

LIMINAL is a research model that does multi-step reasoning **inside a latent graph** rather than in chain-of-thought tokens. The current goal is to **at least match Meta's Coconut (~97%) on ProsQA** under a fair, official protocol. The README describes older phases (affordability tasks, activity gates, external workspace). The live work is the **official ProsQA track** in `results/official/`.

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

## Status (2026-11-14)

| Stage | Result | Summary file |
|---|---|---|
| 3 | Sum aggregation, 3 seeds: official test **500/500 each** | `results/official/stage3_full_runs/SUMMARY.md` |
| 4a | Sum model generalises in size (to 128 nodes), not in depth (fails past 6–7 hops) | `results/official/stage4_harder/SUMMARY.md` |
| 4b | Hop-split and random-T training: modest gains | same file |
| 4c | `max` + random T 4–24 + NLL tie-break: extrapolates in depth (seed 0) | same file |
| 4d | 3 seeds: official test **500/500 each**; 7–16 hops ≥0.91 on every seed at T=3H; T=2H holds only for seed 0 past 12 hops; 24 hops 0.79–0.89 | same file |

Harder synthetic graphs come from `src/data/prosqa_synth.py`. Option in-degrees are equal, so the in-degree shortcut is removed. The evaluation grid is `scripts/stage4_ood_eval.py` (cells A–E).

**Open problems:**
- a hop-agnostic stopping rule (T = number of nodes works; confidence halting doesn't);
- drift at very long T;
- 24-hop accuracy below 0.90;
- seed variance in the per-step propagation rate (some seeds need ~3 steps per hop).

**Next:** Stage 5, a text encoder. Coconut reads raw text, while LIMINAL currently gets pre-parsed facts, and that is the main caveat when comparing the two.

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
