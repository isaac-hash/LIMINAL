# Stage 1 — Leak-Free ProsQA Data Pipeline and Evaluation Harness

**Date:** 2026-11-13
**Status:** Complete, with one open design issue (edge direction, see Limitations 1)
**Built by:** Stage 1 subagent. Reviewed and spot-checked by the main session.

## Purpose

Replace the leaky `dag_filtered` loader with a loader for the **official ProsQA splits**:

| Split | Examples |
|---|---|
| train | 17,886 |
| valid | 300 |
| test | 500 |

Also: an evaluation harness that can't be used to select models on test, and leakage probes that have to pass before results are reported.

## What was built

| File | Contents |
|---|---|
| `src/data/prosqa_official.py` | `load_prosqa_official(path, num_slots=32, seed=0, max_samples=None, bidirectional=True, *, strict_consistency=True)`, `build_official_vocab(records, num_slots=32)` |
| `src/evaluation/official_eval.py` | `evaluate_official(...)`, leakage probes, `bfs_oracle`, `check_query_slots`, `TestSplitAccessError` |
| `scripts/audit_prosqa_official.py` | Runs probes, oracles and dataset statistics on all splits. Writes `audit.json` and `audit_table.txt` here |
| `tests/test_prosqa_official.py` | 14 tests |
| `tests/test_official_eval.py` | 8 tests |

## Design decisions

- **Local entity names.** Each example's nodes are renamed `e{perm[i]}`, using a permutation seeded by (seed, example index). Slot identity therefore carries no information. Graphs with more than `num_slots` nodes raise `ValueError`. The data maximum is 28 and N = 32.
- **One slot per entity.** The vocabulary pre-registers `e0..e{N-1}`, giving entity ids 2..N+1. Since the model routes by `id % N`, that is a bijection: no two entities ever share a slot. `build_from_records` adds no new tokens, so the vocabulary is identical whatever records are passed.
- **No filtering, no depth slicing.** Every JSON edge is included. The question is the original one: root vs. {target, neg_target}.
- **Labels.** A seeded shuffle of an exactly balanced label vector. Fact order is shuffled per example, with the two query facts last.
- **Consistency guard.** The text edges must match the JSON edges (as a multiset). The question's subject and options must match root and {target, neg_target}, and the `answer` must name the target.

## Guardrails

- Node-count `ValueError`.
- Vocabulary assertions: only local names, bijection, no tokens outside the schema.
- Label balance must be within 45–55%.
- `TestSplitAccessError` is raised when `split_name="test"` without `allow_test=True`, and also when test-marked records are passed under another split name.
- Evaluation runs in `eval()` with `no_grad`, and the previous train/eval mode is restored afterwards.
- The audit script exits non-zero if a probe flag is unexplained or the directed oracle is below 100%.

## Verification

**Tests (run by the subagent):**
- Baseline suite before changes: 242 passed, 10 skipped, 0 failed.
- After changes: 280 passed, 10 skipped, 0 failed. This includes the 22 new tests and 16 Stage 2 tests.

**Re-checked by the main session:**
- The 22 Stage 1 tests pass (8.2 s).
- The test-split loader emits only `e\d+` entity tokens.
- Labels are exactly 50/50.
- The in-degree shortcut reproduces on the raw JSON: target has lower in-degree in 251 / 500 examples, tied in 160, higher in 89.

**Dataset statistics:**

| Split | Nodes (min / mean / max) | Facts (min / mean / max) | Hops 3 / 4 / 5 / 6 |
|---|---|---|---|
| train | 14 / 22.85 / 28 | 54 / 112.7 / 176 | 7140 / 7645 / 2541 / 560 |
| valid | 17 / 22.82 / 28 | 76 / 112.7 / 157 | 124 / 133 / 36 / 7 |
| test | 14 / 22.80 / 28 | 58 / 111.9 / 155 | 202 / 217 / 69 / 12 |

- Edges match the question text in every example (0 mismatches). There are no duplicate questions within or across splits.
- **Slot check** (iteration_4 model config with `latent_slots=32`, untrained, 32 records): query slots 32/32 correct, distinct node slots 32/32.

**Leakage probes** (bidirectional facts). Ties count as 0.5. A probe is flagged when it falls outside 0.5 ± 1.96·√(0.25/n).

| Probe | Train | Valid | Test |
|---|---|---|---|
| Majority class | 0.500 | 0.500 | 0.500 |
| Option appears in a relation (the legacy leak) | 0.500 | 0.500 | 0.500 |
| Option has `is_a` | 0.500 | 0.500 | 0.500 |
| Larger local-name index | 0.499 | 0.473 | 0.474 |
| Earlier in fact list, equal fact counts only | 0.496 | 0.531 | 0.550 |
| In-degree / out-degree / fact count | 0.322 **FLAG** | 0.333 **FLAG** | 0.338 **FLAG** |
| Earlier in fact list | 0.436 **FLAG** | 0.470 | 0.448 **FLAG** |
| Undirected distance: closer to root (info only) | 0.863 | 0.878 | 0.866 |

The flagged probes are **properties of ProsQA itself**, not of this pipeline. The degree rule gives the same numbers on the raw JSON edges, and the position probe falls to chance once fact counts are equal. Read in reverse, "pick the option with lower in-degree" scores about 0.66–0.68. Coconut is evaluated on the same data, so this shortcut is available to both systems. It still has to be reported.

**Oracles:**

| Oracle | Train | Valid | Test |
|---|---|---|---|
| Directed BFS, forward-only facts | 1.000 | 1.000 | 1.000 |
| BFS, bidirectional facts | 0.656 | 0.653 | 0.647 |
| `is_a`-oriented, bidirectional facts | 0.942 | 0.945 | 0.951 |

## Limitations and open issues

1. **Edge direction is lost with `bidirectional=True`.** Forward and reverse relation facts look identical to the model, so the facts no longer determine the answer: plain BFS over them gets only about 65%. Stage 2 is instructed to use `bidirectional=False` and to check which way the model's messages flow. Suggested later change, not made: give reverse facts a separate edge channel in `model.py::_build_relation_edges`, with a marker such as `op="inverse"`.
2. **In-degree shortcut (about 0.66–0.68).** Stage 2 must also report accuracy on the **in-degree-tied subset** (98 valid / 160 test examples), where the shortcut gives nothing.
3. The slot check used 32 records and an untrained model.
4. Hop-6 confidence intervals are wide (n = 7 valid, 12 test).
5. The subagent couldn't write this file itself. The main session wrote it from the subagent's draft and its own spot checks.

## Next stage

Stage 2: train with 32 slots and forward-only facts, select on valid only, report per-hop and in-degree-tied accuracy, and score test once with `allow_test=True`.
