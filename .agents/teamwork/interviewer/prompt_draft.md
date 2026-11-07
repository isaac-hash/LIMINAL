Execute the 5-iteration roadmap for LIMINAL (Adaptive Internal-External Latent Workspace) to resolve performance bottlenecks and achieve >= 85% accuracy on reasoning tasks.

Working directory: c:\Users\user\Desktop\LIMINAL
Integrity mode: [OPEN: Integrity mode restrictions]

## Requirements

### R1. Execution of Iteration Roadmap
The team must execute the 5-iteration roadmap sequentially, applying one change per iteration and recording diagnostics before and after each change in `results/iteration_N/`:
- Iteration 1: Approach A (Entity-Factored Encoder) in `src/models/encoder.py`.
- Iteration 2: Approach D (Workspace-Conditioned Readout) in `src/models/readout.py` and `src/models/latent_workspace.py`.
- Iteration 3: Approach C (Anchored Write Gate) in `src/training/losses.py`.
- Iteration 4: Approach B (Curriculum Training on ProntoQA) in `scripts/train_benchmark.py`.
- Iteration 5: If needed, Approach E (Slot VICReg diversity loss in `src/training/losses.py`) and Approach F (Fisher-weighted write gate in `src/models/externaliser.py`).
Stop and declare success once accuracy >= 85% on the target benchmark is achieved.

### R2. Architectural & Computational Constraints
All models and training runs must remain CPU-feasible on the local hardware (AMD Ryzen 3 3250U, 12GB RAM, Windows):
- batch_size <= 16, num_slots 8-16, hidden dim 32-64, reasoning steps 4-6.
- Reasoning must occur by reshaping continuous slot graphs (V_t, E_t, A_t), not by token generation or replacing the slot graph with language models.

## Verification Resources
[OPEN: Existing diagnostic scripts and evaluation commands]

## Acceptance Criteria

### Diagnostic & Performance Targets
- [ ] Iteration 1: Slot cosine similarity < 0.5.
- [ ] Iteration 2: Workspace corruption flip rate > 10%.
- [ ] Iteration 3: Mean write gate value stabilizes in [0.1, 0.4].
- [ ] Iteration 4: >= 85% accuracy on ProntoQA depth 3 [OPEN: benchmark scope confirmation].
- [ ] All metrics and before/after comparisons recorded in `results/iteration_N/`.
