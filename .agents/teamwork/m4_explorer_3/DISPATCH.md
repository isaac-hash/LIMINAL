# Dispatch for m4_explorer_3: Benchmark Baseline & Diagnostic Measurement Strategy

## Mission
Investigate benchmark evaluation tools, determine baseline performance before curriculum training, and formulate the diagnostic verification strategy for Milestone 4 (Approach B: Curriculum Training on ProntoQA) to verify >= 85% accuracy.

## Context & Inputs
- Original user request: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`
- Project scope & architecture: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`
- Current progress: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\progress.md`
- Diagnostic scripts: `scripts/run_eval_benchmarks.py`, `scripts/diagnose_encoding_preservation.py`, `scripts/diagnose_workspace_intervention.py`, `scripts/diagnose_write_gate.py`
- Current model: `results/iteration_3/best.pt`
- Working directory: `c:\Users\user\Desktop\LIMINAL`
- Your state folder: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_3`

## Specific Questions to Answer
1. How does `scripts/run_eval_benchmarks.py` evaluate ProntoQA and ProsQA?
   - What are the exact metrics (accuracy, per-depth accuracy, loss)?
   - How can we measure the baseline accuracy of `results/iteration_3/best.pt` on ProntoQA depth 1, depth 2, and depth 3 to establish `diagnostic_before.json`?
2. What is the baseline accuracy before curriculum training? (Explore code/data or run a quick benchmark evaluation on CPU).
3. How should `diagnostic_after.json` and before/after comparisons be structured in `results/iteration_4/`?
   - Verification of target accuracy >= 85% on depth 3.
   - Non-regression checks: M1 slot cosine similarity < 0.50, M2 workspace corruption flip rate > 10.0%, M3 mean write gate in [0.10, 0.40].
4. How should verification subagents (Reviewers, Challengers, Forensic Auditor) independently verify the >= 85% accuracy claim without risk of data leakage or test set contamination?

## Deliverable
Write your comprehensive analysis and recommendations to:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_3\handoff.md`
Follow the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
Then notify orchestrator via `send_message`.


## 2026-11-08T02:11:03Z
[Message from orchestrator 43c3b275-0da8-4375-b8cd-34ade6c2090a]
You are m4_explorer_3 (Benchmark Diagnostics Explorer).
Your mission is to investigate benchmark evaluation tools, determine baseline performance before curriculum training, and formulate the diagnostic verification strategy for Milestone 4 (Approach B: Curriculum Training on ProntoQA) to verify >= 85% accuracy.
