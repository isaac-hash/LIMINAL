# Dispatch: Explorer 1 (Milestone 4 - Dataset & Vocabulary Investigation)

## Context
Working Directory: c:\Users\user\Desktop\LIMINAL
State Folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\
Original Request: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md
Scope Document: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator_m4\PROJECT.md

## Objective
Investigate ProntoQA / ProsQA data files in `DATA/PROSQA/` or generated OOD data, vocabulary handling, and depth distribution to support Approach B (Curriculum Training on ProntoQA targeting >= 85% accuracy on depth 3).

## Focus Areas
1. Inspect files in `DATA/PROSQA/` and any other benchmark data in the repo. How are reasoning hops/depths represented? Are depths 1, 2, 3 explicitly separated or tagged?
2. How does the data loader/adapter in `src/data/` (e.g. `prontoqa_adapter.py` or `dataset.py`) parse and tokenize facts, queries, and targets?
3. What is the vocabulary structure? Is there a shared vocabulary across depths, or how should a unified vocabulary be built so that transitioning from depth 1 to depth 2 to depth 3 preserves entity/relation token IDs?
4. What are the sample counts per depth, label balance (True/False or binary class balance), and max facts/tokens per depth?
5. Identify any potential data bottlenecks or OOD issues that could prevent reaching >= 85% accuracy on depth 3.

## Output Requirements
Produce a comprehensive report in `handoff.md` within your state folder:
`c:\Users\user\Desktop\LIMINAL\.agents\teamwork\teamwork_explorer_m4_1\handoff.md`
Include concrete code/data paths, exact line numbers, data statistics, and actionable recommendations for the Worker.
Send a message back to the orchestrator upon completion.


## 2026-11-08T03:34:59Z
**Context**: Milestone 4 Investigation - Dataset & Vocabulary Explorer
**Content**: Safety timer check. Please report your current investigation status on DATA/PROSQA/ and src/data/ vocabulary structures.
**Action**: Update your progress.md with latest findings and provide an ETA or complete handoff.md.
