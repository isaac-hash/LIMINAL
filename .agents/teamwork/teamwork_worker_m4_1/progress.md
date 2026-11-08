# Progress Tracking — Milestone 4 (Approach B)

Last visited: 2026-11-08T06:37:36Z

## Current Status
- Verified baseline accuracy on results/iteration_3/best.pt: 52.48% (106 / 202) due to majority collapse.
- Enabled query readout with relational difference vectors `[h_root - h_opt0 || h_root - h_opt1]`.
- Aligned test dataset loading to `load_prosqa_curriculum(test_path, depth=3)` across 500 balanced test samples.
- Discovered structural reasoning step dynamics: reasoning_steps=4 avoids oversmoothing and preserves multi-hop relational separation.
- Completed task-2232: confirmed steady monotonic improvement to 80.20% on test D3 with 0 overfitting.
- Running `task-2518` (bidirectional relation edge trial): Stage 1 reached 96.33%, Stage 2 reached 93.73%, Stage 3 started with Ep 6 Test D3=78.40%, Val D3=75.67%.
- Next: Check Stage 3 completion in task-2518, integrate bidirectional relations into `src/data/prontoqa_adapter.py`, launch formal execution via `scripts/train_benchmark.py` into `results/iteration_4/`, and generate all verification artifacts.
