# Dispatch: Explorer 3 (Milestone 4 - Benchmark Evaluation & Diagnostics Setup)

## Context
Working Directory: c:\Users\user\Desktop\LIMINAL
State Folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\
Original Request: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md

## Objective
Investigate benchmark evaluation tools (`scripts/run_eval_benchmarks.py`, diagnostic scripts in `scripts/`), non-regression test requirements (M1 encoding preservation < 0.5, M2 workspace corruption flip rate > 10%, M3 write gate mean in [0.1, 0.4]), and how `results/iteration_4/` should be structured to verify >= 85% accuracy.

## Focus Areas
1. Examine `scripts/run_eval_benchmarks.py` and evaluation pipelines. How are accuracy metrics computed on ProntoQA (depth 1, depth 2, depth 3) and CLUTRR?
2. What is the current baseline accuracy on ProntoQA depth 3 using the `results/iteration_3/best.pt` checkpoint or an untrained/baseline model?
3. What diagnostic scripts exist and what commands should be run for:
   - Target check: >= 85% accuracy on ProntoQA depth 3.
   - Non-regression 1: Slot cosine similarity < 0.5 (`scripts/diagnose_encoding_preservation.py`).
   - Non-regression 2: Workspace corruption flip rate > 10% (`scripts/diagnose_workspace_intervention.py`).
   - Non-regression 3: Mean write gate value in [0.1, 0.4] (`scripts/diagnose_write_gate.py`).
4. Detail the required files in `results/iteration_4/`:
   - `diagnostic_before.json` (baseline metrics on depth 3 before curriculum)
   - `diagnostic_after.json` (metrics after curriculum training)
   - `eval_benchmarks.json` (full benchmark evaluation)
   - `best.pt` (trained model checkpoint)
   - `config.yaml` (training configuration)
   - `train.log` (complete training logs)
   - `iteration_report.md` (formal iteration report with before/after comparison)
5. Formulate verification instructions for Reviewers, Challengers, and Forensic Auditor.

## Output Requirements
Produce a comprehensive report in `handoff.md` within your state folder:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\handoff.md`
Include exact verification commands, script paths, artifact layout specifications, and actionable recommendations.
Send a message back to the orchestrator upon completion.


## 2026-11-08T03:24:38Z
You are Explorer 3 for Milestone 4 (Approach B: Curriculum Training on ProntoQA).
Read your dispatch instructions in:
c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\DISPATCH.md
Also read:
- ORIGINAL_REQUEST: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
- Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md

Your task is to investigate benchmark evaluation (scripts/run_eval_benchmarks.py), diagnostic scripts, baseline measurements, and result artifact layout for results/iteration_4/.
Produce your comprehensive handoff report at:
c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\handoff.md
Send a completion message back to the orchestrator when done.


## 2026-11-08T03:34:59Z
**Context**: Milestone 4 Investigation - Benchmark Evaluation & Diagnostics Explorer
**Content**: Safety timer check. Please report your current investigation status on benchmark evaluation scripts and baseline depth 3 measurements.
**Action**: Update your progress.md with latest findings and provide an ETA or complete handoff.md.
