# Dispatch for m4_explorer_1: ProntoQA/ProsQA Depth Data & Vocabulary Exploration

## Mission
Investigate the data architecture and vocabulary distribution across reasoning depths (depth 1, depth 2, depth 3) in `DATA/PROSQA/` and `DATA/generated_ood_data/` for Milestone 4 (Approach B: Curriculum Training on ProntoQA).

## Context & Inputs
- Original user request: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`
- Project scope & architecture: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`
- Current progress: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\progress.md`
- Working directory: `c:\Users\user\Desktop\LIMINAL`
- Your state folder: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_1`

## Specific Questions to Answer
1. How is ProntoQA / ProsQA data structured in `DATA/PROSQA/` and `DATA/generated_ood_data/`?
   - What depth splits exist (e.g. depth 1, depth 2, depth 3, depth 4, depth 5)?
   - How are samples represented (facts, query, label, reasoning chains)?
   - What is the class balance (True vs False, or other labels)?
2. How is vocabulary handled in `src/data/` or dataset loaders?
   - How to construct a unified global vocabulary spanning all curriculum depths (depth 1, depth 2, depth 3) so that embedding layers have a consistent fixed size across all curriculum stages?
   - What is the exact vocabulary size, entity tokens, and relation tokens?
3. How should staged datasets and DataLoaders be instantiated for:
   - Stage 1: Depth 1 (elementary single-hop)
   - Stage 2: Depth 2 (two-hop deduction)
   - Stage 3: Depth 3 (three-hop target benchmark)
   - Test / Validation split for final >= 85% accuracy evaluation on Depth 3.
4. Ensure CPU constraints are met (`batch_size <= 16`, num samples feasible on AMD Ryzen 3 3250U).

## Deliverable
Write your comprehensive analysis and recommendations to:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m4_explorer_1\handoff.md`
Follow the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
Then notify orchestrator via `send_message`.
