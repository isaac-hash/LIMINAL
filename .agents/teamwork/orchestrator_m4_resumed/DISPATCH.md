## 2026-11-08T08:23:36Z

You are the Project Orchestrator for the LIMINAL project.

Authoritative User Request from c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md:
<<<REQUEST
Execute the 5-iteration roadmap for LIMINAL (Adaptive Internal-External Latent Workspace) to resolve performance bottlenecks and achieve >= 85% accuracy on reasoning tasks.

Working directory: c:\Users\user\Desktop\LIMINAL
Integrity mode: development

## Requirements

### R1. Execution of Iteration Roadmap & Documentation
Execute the 5-iteration roadmap sequentially, applying one change per iteration:
- Iteration 1: Approach A (Entity-Factored Encoder). In `src/models/encoder.py`, replace `i % N` round-robin modulo scatter with entity-keyed slot assignment and relation edge injection.
- Iteration 2: Approach D (Workspace-Conditioned Readout). In `src/models/readout.py` and `src/models/latent_workspace.py`, fuse internal pooled readout with cross-attention over external workspace records before the decoder.
- Iteration 3: Approach C (Anchored Write Gate). In `src/training/losses.py`, replace raw L1 sparsity with bounded entropy plus target rate penalty (e.g. 20% active) and add an auxiliary workspace prediction probe.
- Iteration 4: Approach B (Curriculum Training on ProntoQA). In `scripts/train_benchmark.py`, implement staged depth curriculum (depth 1 -> 2 -> 3) on ProntoQA data in `DATA/PROSQA/` or generated OOD data.
- Iteration 5: If needed, Approach E (Slot VICReg diversity loss in `src/training/losses.py`) and Approach F (Fisher-weighted write gate in `src/models/externaliser.py`).
Stop and declare success once accuracy >= 85% is achieved on the target benchmark (the team decides based on progress across iterations whether ProntoQA depth 3 alone or ProntoQA + CLUTRR is evaluated).

Each iteration and its effects must be explicitly documented in an iteration report within its dedicated directory (`results/iteration_N/`). Results, logs, and metrics must be preserved per iteration and must not be overwritten by subsequent iterations.

### R2. Architectural & Computational Constraints
All models and training runs must remain CPU-feasible on the local hardware (AMD Ryzen 3 3250U, 12GB RAM, Windows):
- `batch_size <= 16`, `num_slots 8-16`, `hidden_dim 32-64`, reasoning steps `4-6`.
- Reasoning must occur by reshaping continuous slot graphs (V_t, E_t, A_t), not by token generation or replacing the slot graph with language models.

## Verification Resources
The team can adapt existing diagnostic and evaluation scripts in `scripts/`:
- `scripts/diagnose_encoding_preservation.py`
- `scripts/diagnose_workspace_intervention.py`
- `scripts/run_eval_benchmarks.py`
The team is responsible for implementing or adapting diagnostic scripts and logging all metrics, reports, and before/after comparisons into isolated `results/iteration_N/` directories.

## Acceptance Criteria

### Diagnostic & Performance Targets
- [x] Iteration 1: Slot cosine similarity < 0.5. (PASSED: 0.3139 / 0.1415)
- [x] Iteration 2: Workspace corruption flip rate > 10%. (PASSED: 24.40%)
- [x] Iteration 3: Mean write gate value stabilizes in [0.1, 0.4]. (PASSED: 0.250000)
- [ ] Iteration 4: >= 85% accuracy achieved on the target benchmark (e.g. ProntoQA depth 3).
- [ ] Each iteration has an isolated, preserved `results/iteration_N/` directory that is not overwritten by subsequent iterations, containing complete before/after metrics and an iteration report documenting the changes and their observed effects.
REQUEST>>>

Working directory: c:\Users\user\Desktop\LIMINAL
Your State Folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\
Project Planning & Status:
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\PROJECT.md
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\GATE_STATUS.md
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\progress.md
- c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4_resumed\EXPLORER_SYNTHESIS.md

Current State & Resume Instructions:
1. Milestones 1, 2, and 3 are 100% COMPLETE, VERIFIED, and FROZEN. Do NOT re-execute or overwrite results/iteration_1/, results/iteration_2/, or results/iteration_3/.
2. Resume execution directly at Milestone 4 (Approach B: Curriculum Training on ProntoQA targeting >= 85% accuracy on Depth 3).
3. Previous exploration and worker trials established:
   - Staged depth curriculum (Stage 1: D1 -> Stage 2: 70% D2 + 30% D1 -> Stage 3: 70% D3 + 15% D2 + 15% D1)
   - Relational query difference vectors `[h_root - h_opt0 || h_root - h_opt1]`
   - Reasoning steps $T=4$ to prevent slot graph over-smoothing
   - Bidirectional relation edge message passing in `.agents/teamwork/teamwork_worker_m4_1/test_bidirectional.py`
   - Previous run reached 80.20% test accuracy on Depth 3.
4. Dispatch Worker to integrate the winning bidirectional relation edges into `src/data/prontoqa_adapter.py` and `scripts/train_benchmark.py`, execute formal training into `results/iteration_4/`, run before/after diagnostics, and verify all 9 required artifacts in `results/iteration_4/`.
5. Convene the 5-agent verification panel (Reviewers 1 & 2, Challengers 1 & 2, Forensic Auditor) to verify >= 85% accuracy and non-regression of Milestones 1-3.
6. If >= 85% is achieved, claim victory to sentinel for independent audit. If below 85%, activate Milestone 5 (Approaches E & F).
Do not write code directly; orchestrate your team via subagents. Keep BRIEFING.md and progress.md updated.