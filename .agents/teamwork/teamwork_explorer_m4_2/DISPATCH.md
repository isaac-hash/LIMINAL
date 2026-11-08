# Dispatch: Explorer 2 (Milestone 4 - Curriculum Staging & Training Architecture)

## Context
Working Directory: c:\Users\user\Desktop\LIMINAL
State Folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_2\
Original Request: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md

## Objective
Investigate `scripts/train_benchmark.py`, existing training loops (`src/training/trainer.py`), configuration files, and curriculum training architectures to design the staged depth curriculum (depth 1 -> 2 -> 3) on ProntoQA to achieve >= 85% accuracy.

## Focus Areas
1. Examine `scripts/train_benchmark.py` and any related training scripts. How does it currently train models? Does it support curriculum stages or progressive datasets?
2. How should staged curriculum (depth 1 -> depth 2 -> depth 3) be structured? Should it advance across epochs (e.g. stage 1 epochs 1-3, stage 2 epochs 4-6, stage 3 epochs 7-10), or metric-gated?
3. How should optimizer state, learning rate schedule, and model weights be preserved or adapted across curriculum transitions?
4. How do model hyperparameters (hidden_dim 32-64, num_slots 8-16, reasoning_steps 4-6, batch_size <= 16 on CPU) interact with the training speed and convergence? What is the expected runtime per epoch on local AMD Ryzen 3 3250U CPU?
5. How should the training loss (classification CE + Approach C anchored write gate + bounded entropy + auxiliary probe) be configured during curriculum training to maintain write gate stabilization in [0.1, 0.4] while maximizing classification accuracy?
6. Formulate a concrete implementation plan for the Worker to modify `scripts/train_benchmark.py` (and any necessary config/helpers).

## Output Requirements
Produce a comprehensive report in `handoff.md` within your state folder:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_2\handoff.md`
Include concrete code paths, exact line numbers, algorithm design, and actionable recommendations for the Worker.
Send a message back to the orchestrator upon completion.


## 2026-11-08T03:38:58Z
**Context**: Milestone 4 Investigation - Curriculum Architecture Explorer
**Content**: Heartbeat check. Explorer 1 and Explorer 3 have completed their handoff reports with major discoveries (adapter parsing defects, vocabulary compaction, weight loading mismatch in run_eval_benchmarks, baseline accuracy analysis). How is your curriculum staging design and handoff report progressing?
**Action**: Please finalize your handoff.md report and send a completion message so we can synthesize findings and dispatch the Worker.
