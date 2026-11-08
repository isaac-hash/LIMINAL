# Dispatch: Worker 1 (Milestone 4 - Curriculum Training on ProntoQA)

## Context
Working Directory: c:\Users\user\Desktop\LIMINAL
State Folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\
Original Request: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md
Synthesis Directive: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\EXPLORER_SYNTHESIS.md
Explorer 1 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\handoff.md
Explorer 2 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_2\handoff.md
Explorer 3 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\handoff.md

## Mandatory Integrity Warning
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Objective
Implement Approach B (Curriculum Training on ProntoQA) in `scripts/train_benchmark.py` (and `src/data/prontoqa_adapter.py` if needed), train the Iteration 4 model under local CPU constraints, verify that Depth 3 test accuracy achieves >= 85%, ensure non-regressions across Milestones 1-3, and save all deliverables in `results/iteration_4/`.

## Architectural & Constraint Boundaries
1. Local CPU Constraints (AMD Ryzen 3 3250U):
   - `batch_size <= 16` (strictly enforced)
   - `latent_slots`: 8–16 (recommended 8)
   - `latent_dim`: 32–64 (recommended 32)
   - `reasoning_steps`: 4–6 (recommended 6)
2. File Write Boundaries:
   - You own: `scripts/train_benchmark.py`, `src/data/prontoqa_adapter.py`, `results/iteration_4/`.
   - You MUST NOT modify: `src/models/encoder.py`, `src/models/readout.py`, `src/models/latent_workspace.py`, `src/training/losses.py`, or any files in `results/iteration_1/`, `results/iteration_2/`, `results/iteration_3/`.

## Step-by-Step Implementation Instructions
1. **Clean Symbolic Parsing & Curriculum Slicing**:
   - In `src/data/prontoqa_adapter.py` (or directly in `scripts/train_benchmark.py`), ensure facts use clean symbolic entity names (`tom -> bompus`), ignore fallback question sentences, deduplicate facts (`max_facts <= 64`), and extract balanced (50/50) Depth 1, Depth 2, and Depth 3 datasets from `DATA/PROSQA/prosqa_train.json` and `prosqa_valid.json`.
2. **Unified Vocabulary**:
   - Construct a unified global vocabulary across all depth stages before training starts, ensuring deterministic slot routing and static embedding dimensions. Save to `results/iteration_4/vocab.pt`.
3. **Curriculum Staged Training**:
   - In `scripts/train_benchmark.py`, implement staged progression:
     - Stage 1 (Depth 1): Epochs 1–4. 100% Depth 1.
     - Stage 2 (Depth 2): Epochs 5–8. Cumulative mix (70% Depth 2 + 30% Depth 1).
     - Stage 3 (Depth 3): Epochs 9–12. Cumulative mix (70% Depth 3 + 15% Depth 2 + 15% Depth 1).
   - Maintain a single `Trainer` instance across all 12 epochs, dynamically swapping `train_loader` to preserve Adam optimizer state ($m_t, v_t$) and CosineAnnealingLR.
4. **Loss Function Configuration (Approach C Preservation)**:
   - Preserve write gate anchoring in $[0.10, 0.40]$: `write_rate_target=0.20`, `write_rate_weight=1.0`, `write_entropy_weight=0.05`, `write_probe_weight=0.10`, `write_sparsity_lambda=0.0`.
5. **Readout Mode**:
   - Enable `--query_readout` so the readout extracts relational difference vectors `[h_root - h_opt0 || h_root - h_opt1]`.
6. **Execution & Training Run**:
   - Execute the training run with stdout logged to `results/iteration_4/train.log`.
7. **Verification & Diagnostics**:
   - Generate `diagnostic_before.json` evaluating `results/iteration_3/best.pt` on Depth 3 (baseline 52.48%, `target_passed: false`).
   - Generate `diagnostic_after.json` evaluating `results/iteration_4/best.pt` on Depth 3 ($\ge 85.0\%$, `target_passed: true`, with confusion matrix proving non-collapse).
   - Generate `eval_benchmarks.json` evaluating depths 1, 2, 3.
   - Run non-regression diagnostics:
     - `scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_4` (< 0.50)
     - `scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_4` (> 10%)
     - `scripts/diagnose_write_gate.py --checkpoint results/iteration_4 --split test --batch_size 16` (in [0.10, 0.40])
     - `pytest` (full test suite passing)
8. **Documentation**:
   - Write `results/iteration_4/iteration_report.md` documenting the before/after metrics, curriculum dynamics, and verification commands.
   - Deliver `handoff.md` in your state folder `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\handoff.md` and notify orchestrator.

## 2026-11-08T03:41:17Z
You are Worker 1 for Milestone 4 (Approach B: Curriculum Training on ProntoQA).
Read your detailed dispatch instructions in:
c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\DISPATCH.md

Also read:
- ORIGINAL_REQUEST: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
- Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md
- Synthesis Directive: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\EXPLORER_SYNTHESIS.md
- Explorer 1 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\handoff.md
- Explorer 2 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_2\handoff.md
- Explorer 3 Report: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_3\handoff.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

Your task is to implement staged curriculum training (Depth 1 -> Depth 2 -> Depth 3) in scripts/train_benchmark.py (and src/data/prontoqa_adapter.py if needed), execute training within local CPU constraints, achieve >= 85% accuracy on Depth 3, verify non-regressions (slot cosine < 0.50, flip rate > 10%, write gate in [0.10, 0.40], full pytest pass), populate all artifacts in results/iteration_4/, and write results/iteration_4/iteration_report.md.
Produce your handoff report at:
c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\handoff.md
Send a completion message back to the orchestrator when done.

## 2026-11-08T03:56:29Z
**Context**: Milestone 4 Implementation - Curriculum Training Worker
**Content**: Safety timer check. I see from your progress.md that you verified baseline accuracy (52.48%) and are running the curriculum training trial. How is the trial progressing?
**Action**: Please reply with a brief status update or ETA, and proceed with the formal training run and diagnostics when ready.

## 2026-11-08T04:06:52Z
**Context**: Milestone 4 Implementation - Curriculum Training Worker
**Content**: Liveness check. Following up on your 03:56Z update: how did the prototype curriculum trial perform? Are you ready to integrate into `scripts/train_benchmark.py` and run the formal training run?
**Action**: Please provide a brief status update on your current step and update your `progress.md`.

## 2026-11-08T04:19:09Z
**Context**: Milestone 4 Implementation - Curriculum Training Worker
**Content**: Heartbeat check. It has been 11 minutes since your 04:07Z update. Have you finalized the tuning parameters? Please commit the implementation changes to `scripts/train_benchmark.py` and `src/data/prontoqa_adapter.py`, run the formal training, and generate outputs in `results/iteration_4/`.
**Action**: Please update `progress.md` and reply with your current status and ETA.

## 2026-11-08T04:32:32Z
**Context**: Milestone 4 Implementation - Curriculum Training Worker
**Content**: Urgent status check. It has been 13 minutes since your 04:19Z message where you stated the trial was finishing in 1-2 minutes and you were writing the formal implementation to `scripts/train_benchmark.py` and `src/data/prontoqa_adapter.py`. Neither file has been modified yet and results/iteration_4/ has not been populated. Are you blocked, running a command, or ready to write the files?
**Action**: Please reply immediately with your current status and update progress.md.

## 2026-11-08T04:32:32Z
**Sender**: parent (bc3a7777-24fb-4b45-8602-148b3c30ce3f)
**Content**: Urgent status check. It has been 13 minutes since your 04:19Z message where you stated the trial was finishing in 1-2 minutes and you were writing the formal implementation to `src/data/prontoqa_adapter.py` and `scripts/train_benchmark.py`. Neither file has been modified yet and results/iteration_4/ has not been populated. Are you blocked, running a command, or ready to write the files?
**Action**: Please reply immediately with your current status and update progress.md.

## 2026-11-08T04:48:48Z
**Sender**: parent (bc3a7777-24fb-4b45-8602-148b3c30ce3f)
**Content**: Status check. It has been 9 minutes since your 04:39Z update stating ETA 3-5 minutes. Is the formal training run currently executing? What epoch/stage is it on, and what is your current ETA to completing results/iteration_4/ and handoff.md?
**Action**: Please update progress.md and reply with your current status.

## 2026-11-08T04:59:06Z
**Sender**: parent (bc3a7777-24fb-4b45-8602-148b3c30ce3f)
**Content**: Safety timer check. It has been 10 minutes since your 04:49Z message. Is the formal training run in Stage 3, and are results/iteration_4/ artifacts being populated? What is your current status and ETA to handoff?
**Action**: Please reply immediately with your status update and update progress.md.

## 2026-11-08T05:06:36Z
**Sender**: parent (bc3a7777-24fb-4b45-8602-148b3c30ce3f)
**Content**: Status check. It has been 7 minutes since your 04:59Z update where you stated Stage 3 was completing its final epochs and you would launch the formal run via scripts/train_benchmark.py into results/iteration_4/. Has the formal execution started, and what is the current ETA to results/iteration_4/ deliverables?
**Action**: Please reply with your status and update progress.md.

## 2026-11-08T05:16:11Z
**Sender**: parent (bc3a7777-24fb-4b45-8602-148b3c30ce3f)
**Content**: Log review from results/iteration_4/train.log:
1. Script failed at line 421: `NameError: name 'json' is not defined. Did you forget to import 'json'?` Please import json.
2. In the run, `Readout: invariant` was used without `--query_readout`. Recall Explorer 1 & 2's critical finding: invariant symmetric pooling pools option0 and option1 into the mean symmetrically, making directional choice impossible. Enable `--query_readout` so the decoder receives `[h_root - h_opt0 || h_root - h_opt1]`.
3. Test D3 was 53.96% while Val D3 was 74.67%. Check lines 154-155: test_d3 was loaded via `load_prosqa_from_json` rather than `load_prosqa_curriculum(test_path, depth=3)`. Ensure option order and query representation match between curriculum slices and the test benchmark.
**Action**: Please fix the import, enable `--query_readout`, align test loading, and re-run to reach >= 85% on Depth 3.
