## 2026-11-08T08:25:10Z
You are the Milestone 4 Implementation Worker for the LIMINAL project.

Working directory: c:\Users\user\Desktop\LIMINAL
Your state folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_2\
Parent conversation ID: a058bdf1-8d58-4ff6-bb06-e139d61eeda2

MANDATORY FIRST STEP:
Read c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md completely.
Also read:
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\PROJECT.md
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\EXPLORER_SYNTHESIS.md
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\test_bidirectional.py
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\progress.md

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

SCOPE & WRITE BOUNDARIES:
- You exclusively own:
  - `src/data/prontoqa_adapter.py`
  - `scripts/train_benchmark.py`
  - `results/iteration_4/` (create this directory for all outputs)
- STRICTLY PROHIBITED:
  - DO NOT modify files owned by previous milestones: `src/models/encoder.py`, `src/models/readout.py`, `src/models/latent_workspace.py`, `src/training/losses.py`.
  - DO NOT modify or overwrite any file in `results/iteration_1/`, `results/iteration_2/`, or `results/iteration_3/`.

TASK OBJECTIVE:
Execute Milestone 4 (Approach B: Curriculum Training on ProntoQA) to achieve >= 85.0% accuracy on Depth 3 test set on local CPU.

CONTEXT & WINNING STRATEGY FROM M4_1:
Prior worker investigation found:
1. Bidirectional relation edges (`subj -> obj` AND `obj -> subj`) allow message passing to reach the target concept from both directions, boosting accuracy from 80.20% towards >= 85%.
2. Reasoning steps T=4 prevents oversmoothing and preserves relational separation.
3. Query readout with difference vectors `[h_root - h_opt0 || h_root - h_opt1]` provides directional disambiguation.
4. Balanced dataset slicing on `DATA/PROSQA/`:
   - Stage 1: D1 (3-4 epochs)
   - Stage 2: Mix (70% D2 + 30% D1) (3-4 epochs)
   - Stage 3: Mix (70% D3 + 15% D2 + 15% D1) (6 epochs)
   Maintain a single Trainer instance to preserve Adam optimizer moments across stages.
5. CPU feasibility: batch_size=16, latent_slots=16, latent_dim=64 (or 32), reasoning_steps=4.

REQUIRED DELIVERABLES IN `results/iteration_4/`:
1. `diagnostic_before.json`: Baseline depth 3 accuracy (52.48%, `target_passed: false`, confusion matrix)
2. `diagnostic_after.json`: Depth 3 test accuracy >= 85.0% (`target_passed: true`, confusion matrix, balanced accuracy)
3. `eval_benchmarks.json`: Detailed accuracy metrics across Depths 1, 2, and 3 on train, valid, and test
4. `best.pt`: Checkpoint with highest validation accuracy (loadable with `torch.load` and `strict=True`)
5. `last.pt`: Final epoch checkpoint
6. `config.yaml`: Complete YAML config used for training
7. `vocab.pt`: Saved unified Vocabulary
8. `metrics.json` and `metrics.csv`: Per-epoch loss and accuracy metrics
9. `train.log`: Full console training log
10. `iteration_report.md`: Formal markdown report detailing Approach B changes, before/after metrics, verification commands, and non-regression checks.

VERIFICATION COMMANDS TO RUN:
- Execute your training and evaluation script.
- Run `pytest` to verify all existing unit tests pass without regressions.
- Verify non-regression of prior milestones:
  - M1: Slot cosine similarity < 0.5 (using `scripts/diagnose_encoding_preservation.py` or equivalent check on M4 model)
  - M2: Workspace corruption flip rate > 10% (using `scripts/diagnose_workspace_intervention.py` or equivalent check on M4 model)
  - M3: Mean write gate in [0.1, 0.4]

When finished, write `handoff.md` in your state folder with complete details (Observation, Logic Chain, Caveats, Conclusion, Verification Commands & Outputs) and notify the parent via `send_message`.
