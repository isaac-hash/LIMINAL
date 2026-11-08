# BRIEFING — 2026-11-08T03:42:00Z

## Mission
Implement Approach B (Staged Curriculum Training on ProntoQA/ProsQA Depth 1 -> 2 -> 3), train Iteration 4 model under local CPU constraints, achieve >= 85% accuracy on Depth 3, verify non-regressions, and deliver complete results in results/iteration_4/.

## 🔒 My Identity
- Archetype: worker
- Roles: implementer, qa, specialist
- Working directory: c:\Users\user\Desktop\LIMINAL
- State folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_worker_m4_1\
- Original parent: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Milestone: Milestone 4 (Approach B: Curriculum Training on ProntoQA)

## 🔒 Key Constraints
- batch_size <= 16 (strictly enforced)
- latent_slots: 8-16 (recommended 8)
- latent_dim: 32-64 (recommended 32)
- reasoning_steps: 4-6 (recommended 6)
- Owned files: scripts/train_benchmark.py, src/data/prontoqa_adapter.py, results/iteration_4/
- Prohibited from modifying: src/models/encoder.py, src/models/readout.py, src/models/latent_workspace.py, src/training/losses.py, results/iteration_1/, results/iteration_2/, results/iteration_3/
- Mandatory integrity: NO cheating, NO hardcoding test results, NO dummy facades. Forensic auditor verification.

## Current Parent
- Conversation ID: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Updated: not yet

## Task Summary
- **What to build**: Staged depth curriculum training (Depth 1 -> 2 -> 3) with clean symbolic parsing, unified global vocabulary, cumulative rehearsal, and continuous optimizer state in scripts/train_benchmark.py (and src/data/prontoqa_adapter.py).
- **Success criteria**:
  1. Depth 3 test accuracy >= 85.0% on balanced ProsQA test benchmark.
  2. Confusion matrix proves non-collapse (balanced predictions, TPR/TNR > 80%).
  3. M1 non-regression: Slot cosine similarity < 0.50.
  4. M2 non-regression: Workspace corruption flip rate > 10.0%.
  5. M3 non-regression: Mean write gate in [0.10, 0.40].
  6. Regression test suite: full pytest passes.
  7. Deliverables in results/iteration_4/ fully populated.
- **Interface contracts**: PROJECT.md § Interface Contracts
- **Code layout**: PROJECT.md § Code Layout & Write Boundaries

## Key Decisions Made
- Use clean symbolic parsing to eliminate 2,184 fallback hash keys and connect semantic relation edges (tom -> bompus) directly into slot adjacency.
- Build unified global vocabulary across all depth stages before training starts.
- Maintain single continuous Trainer instance across all 12 epochs (4 per stage) to preserve Adam moments (m_t, v_t) and CosineAnnealingLR.
- Configure write gate loss with write_rate_target=0.20, write_rate_weight=1.0, write_entropy_weight=0.05, write_probe_weight=0.10 (preserving M3).
- Enable query_readout=True for directional option discrimination.

## Artifact Index
- scripts/train_benchmark.py — Main training script with curriculum staging
- src/data/prontoqa_adapter.py — ProntoQA / ProsQA data adapter
- results/iteration_4/ — Iteration 4 output directory with checkpoints, diagnostics, report

## Change Tracker
- **Files modified**: None yet
- **Build status**: pytest passing (228 passed, 10 skipped)
- **Pending issues**: None

## Quality Status
- **Build/test result**: pytest pass
- **Lint status**: clean
- **Tests added/modified**: pending

## Loaded Skills
None
