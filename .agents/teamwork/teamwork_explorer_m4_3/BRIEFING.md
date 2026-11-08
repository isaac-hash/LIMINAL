# BRIEFING — 2026-11-08T03:36:00Z

## Mission
Investigate benchmark evaluation (`scripts/run_eval_benchmarks.py`), diagnostic scripts, baseline measurements, and result artifact layout for `results/iteration_4/` (Milestone 4: Curriculum Training on ProntoQA).

## 🔒 My Identity
- Archetype: explorer
- Roles: investigation, benchmark evaluation analysis, non-regression verification design, artifact layout specification
- Working directory: c:\Users\user\Desktop\LIMINAL
- State folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3
- Original parent: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Milestone: Milestone 4 (Iteration 4: Curriculum Training on ProntoQA)

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- CPU-feasible execution constraints (batch_size <= 16, num_slots 8-16, hidden_dim 32-64, reasoning_steps 4-6)
- Strict non-regression targets:
  - M1 encoding preservation: Slot cosine similarity < 0.5
  - M2 workspace corruption flip rate > 10%
  - M3 write gate mean in [0.1, 0.4]
- Target benchmark accuracy: >= 85% on ProntoQA depth 3
- Isolated results directory: results/iteration_4/ preserving all artifacts without overwriting earlier iterations

## Current Parent
- Conversation ID: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Updated: 2026-11-08T03:35:00Z

## Investigation State
- **Explored paths**:
  - `scripts/run_eval_benchmarks.py`
  - `scripts/diagnose_encoding_preservation.py`
  - `scripts/diagnose_workspace_intervention.py`
  - `scripts/diagnose_write_gate.py`
  - `results/iteration_1/`, `results/iteration_2/`, `results/iteration_3/`
  - `DATA/PROSQA/` and `DATA/generated_ood_data/`
  - `tests/test_challenger_m3_non_regression.py`, `tests/test_adversarial_m3.py`
- **Key findings**:
  - `run_eval_benchmarks.py` instantiates `SequentialReasoningModel` and calls `load_checkpoint` with `strict=False`. Because `train_benchmark.py` checkpoints use `ReasoningModel` (bare keys `encoder.*`, etc.), all 56 keys fail to match `base_model.*`, silently evaluating random weights.
  - Baseline on ProsQA depth 3 (`DATA/PROSQA`) using `results/iteration_3/best.pt` is 52.48% (106/202), and overall is 48.00% (240/500). Root cause: model collapsed to predicting constant class 1 (Counter({1: 500})).
  - Baseline on `DATA/generated_ood_data` canonical `*ProofsOnly*.json` files is 100/100 (100%) because all examples have label 1 (no negative examples exist in ProofsOnly files).
  - All 3 non-regression diagnostic scripts pass on `results/iteration_3/best.pt`:
    - Slot cosine: 0.1415 (< 0.50 -> PASSED)
    - Causal workspace flip rate: 17.00% (> 10.0% -> PASSED)
    - Write gate mean: 0.250000 in [0.10, 0.40] (PASSED)
  - Full regression test suite (`pytest`) passes: 228 passed, 10 skipped in ~28s.
- **Unexplored areas**: None for Explorer 3 scope.

## Key Decisions Made
- Discovered and documented the `SequentialReasoningModel` silent weight loading bug in `run_eval_benchmarks.py`.
- Formulated artifact requirements for `results/iteration_4/` and detailed verification protocols for Reviewer, Challenger, and Auditor.

## Artifact Index
- DISPATCH.md — Dispatch instructions and incoming prompt
- BRIEFING.md — Persistent working memory
- progress.md — Liveness heartbeat and progress tracker
- handoff.md — Comprehensive handoff report
