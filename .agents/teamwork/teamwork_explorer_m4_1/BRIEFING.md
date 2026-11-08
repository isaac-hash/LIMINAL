# BRIEFING — 2026-11-08T03:38:45Z

## Mission
Investigate ProntoQA / ProsQA data files, vocabulary handling, depth distribution, and data loading across depths 1, 2, 3 to support Milestone 4 Curriculum Training (>=85% accuracy on depth 3).

## 🔒 My Identity
- Archetype: explorer
- Roles: explorer
- Working directory: c:\Users\user\Desktop\LIMINAL
- State folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\
- Original parent: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Milestone: Milestone 4 (Approach B: Curriculum Training on ProntoQA)

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- Enforce batch_size <= 16, num_slots 8-16, hidden_dim 32-64, reasoning_steps 4-6 on CPU
- Write only to your own state folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\

## Current Parent
- Conversation ID: bc3a7777-24fb-4b45-8602-148b3c30ce3f
- Updated: 2026-11-08T03:34:59Z

## Investigation State
- **Explored paths**: `DATA/PROSQA/`, `DATA/generated_ood_data/`, `src/data/prontoqa_adapter.py`, `src/data/dataset.py`, `src/models/model.py`, `results/iteration_3/vocab.pt`, `results/eval_prosqa_*`, `results/diagnostics/`
- **Key findings**:
  - `DATA/PROSQA/` has 17,886 train, 300 valid, 500 test samples; exact 50/50 balance; proof depths 3-6; 55 static ontology symbols 100% shared across train, valid, and test.
  - `DATA/generated_ood_data/` has 79 few-shot prompt files with 100 positive-only demonstration samples each (zero negative labels), making it unsuited for binary classification.
  - Identified 4 adapter root-cause defects in `src/data/prontoqa_adapter.py`: numeric disconnected edges (`"1 -> 2"`), question fallback hashes (2,184 spurious keys in `vocab.keys`), target index leakage, and fact redundancy (165-382 facts).
  - Clean symbolic parsing reduces fact sequence length by 74% (from ~165 down to 43 facts) and vocabulary size by 93.8% (from 2,392 down to 149).
  - Verified proof slicing for curriculum: intermediate targets from `steps[depth-1]` paired with provably unreachable `neg_target` yield balanced 100% solvable Depth 1, Depth 2, Depth 3 datasets with 100% oracle reachability accuracy.
  - Prototype curriculum tests showed Stage 1 (Depth 1) reaches 90.5%, Stage 2 (Depth 2) reaches 89.0%, and Depth 3 accuracy jumps from 48% to >73% on small subsets, validating Approach B.
- **Unexplored areas**: None. All 5 focus areas thoroughly resolved.

## Key Decisions Made
- Selected `DATA/PROSQA/` as the canonical target dataset for Milestone 4 Approach B.
- Specified clean symbolic parsing and unified vocabulary built across all depths.
- Recommended `--query_readout`, `latent_slots=16`, `latent_dim=48`, and `reasoning_steps=5` for Worker.

## Artifact Index
- handoff.md — Comprehensive handoff report with 5 required sections
- progress.md — Liveness heartbeat and step tracker
- BRIEFING.md — Working memory index
