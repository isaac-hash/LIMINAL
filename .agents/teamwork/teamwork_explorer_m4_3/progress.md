# Progress — Explorer 3 (Milestone 4)
Last visited: 2026-11-08T03:36:35Z

## Status
- [x] Initialized DISPATCH.md, BRIEFING.md, and progress.md
- [x] Inspected `scripts/run_eval_benchmarks.py` and evaluation pipelines:
  - Critical discovery: `run_eval_benchmarks.py` loads checkpoints using `SequentialReasoningModel` with `strict=False`. However, `train_benchmark.py` checkpoints use `ReasoningModel` (bare keys `encoder.*`, `workspace.*`, `decoder.*`), so 56/56 keys fail to match `base_model.*`! The model was running with uninitialized random weights when evaluated via `run_eval_benchmarks.py`.
- [x] Inspected diagnostic scripts:
  - `scripts/diagnose_encoding_preservation.py`: Inter-slot Cosine = 0.1415 (< 0.50 -> PASSED).
  - `scripts/diagnose_workspace_intervention.py`: Max corruption flip rate = 17.00% (> 10.0% -> PASSED).
  - `scripts/diagnose_write_gate.py`: Mean write gate = 0.250000 (in [0.10, 0.40] -> PASSED).
- [x] Determined baseline metrics on ProntoQA / ProsQA depth 3 using `results/iteration_3/best.pt`:
  - When evaluated directly with `ReasoningModel` on ProsQA test set:
    - Hop 3: 106/202 = 52.48% (chance level).
    - Hop 4: 96/217 = 44.24%.
    - Hop 5: 33/69 = 47.83%.
    - Hop 6: 5/12 = 41.67%.
    - Overall: 240/500 = 48.00%.
    - Root cause: The model has completely collapsed to predicting constant class 1 (all 500 predictions are class 1).
    - On `DATA/generated_ood_data` (400 examples across hops 1-4), all examples in canonical `*ProofsOnly*.json` files are 100% positive proofs (label 1). Constant class 1 prediction trivially scores 100%, but 62/90 entities and 1236/1255 keys are OOV relative to `results/iteration_3/vocab.pt`.
- [x] Specified artifact requirements for `results/iteration_4/` (`diagnostic_before.json`, `diagnostic_after.json`, `eval_benchmarks.json`, `best.pt`, `last.pt`, `config.yaml`, `train.log`, `metrics.json`, `metrics.csv`, `vocab.pt`, `iteration_report.md`).
- [x] Formulated verification instructions for Reviewers, Challengers, and Forensic Auditor.
- [x] Finalized comprehensive `handoff.md`.
- [x] Notified orchestrator.
