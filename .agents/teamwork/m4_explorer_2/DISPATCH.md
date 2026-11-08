# Dispatch for m4_explorer_2: Staged Curriculum Training Architecture Exploration

## Mission
Investigate and design the staged depth curriculum training architecture (depth 1 -> 2 -> 3) in `scripts/train_benchmark.py` for Milestone 4 (Approach B: Curriculum Training on ProntoQA) to achieve >= 85% accuracy on reasoning tasks.

## Context & Inputs
- Original user request: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`
- Project scope & architecture: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`
- Current progress: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\progress.md`
- Existing scripts: `scripts/train_benchmark.py`, `src/training/trainer.py`, `src/training/sequential_trainer.py`, `src/utils/config.py`
- Checkpoints: `results/iteration_3/best.pt`
- Working directory: `c:\Users\user\Desktop\LIMINAL`
- Your state folder: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_2`

## Specific Questions to Answer
1. How does `scripts/train_benchmark.py` currently train models on benchmarks?
   - What arguments, configs, and training loops does it use?
2. How should the staged depth curriculum (depth 1 -> 2 -> 3) be structured in `scripts/train_benchmark.py`?
   - Epoch budget per stage (e.g., 3-4 epochs depth 1, 3-4 epochs depth 2, 4-6 epochs depth 3, total 10-14 epochs)? Or accuracy-gated transition (e.g., advance when stage validation accuracy >= 80% or after N epochs)?
   - Optimizer & LR schedule across transitions: should Adam optimizer state be preserved or reset? What learning rate schedule prevents catastrophic forgetting of earlier hops?
   - Should training start from scratch with curriculum, or warm-start from `results/iteration_3/best.pt`? Recommend the most reliable strategy for achieving >= 85% accuracy on depth 3.
3. How should model evaluation and checkpointing work?
   - Track per-stage train/val accuracy, write gate mean, slot cosine similarity.
   - Save final best model on depth 3 validation accuracy to `results/iteration_4/best.pt`.
   - Ensure all 9 required artifacts are produced in `results/iteration_4/`.
4. Ensure CPU constraints are strictly satisfied (`batch_size <= 16`, `num_slots 8-16`, `hidden_dim 32-64`, `reasoning_steps 4-6`).

## Deliverable
Write your comprehensive analysis and recommendations to:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_2\handoff.md`
Follow the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
Then notify orchestrator via `send_message`.


## 2026-11-08T02:11:03Z
You are m4_explorer_2 (Curriculum Architecture Explorer).
Your mission is to investigate and design the staged depth curriculum training architecture (depth 1 -> 2 -> 3) in `scripts/train_benchmark.py` for Milestone 4 (Approach B: Curriculum Training on ProntoQA) to achieve >= 85% reasoning accuracy.

Read your task description in:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_2\DISPATCH.md`
Also read:
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\progress.md`

Your state folder is:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_2`

Execute read-only exploration and analysis. When done, write your structured report to:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_2\handoff.md`
Then send a notification message back to the orchestrator.
