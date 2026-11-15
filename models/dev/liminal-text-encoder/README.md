# liminal-text-encoder (working copy)

An editable copy of the Stage 4e seed-1 weights, used as the starting point for Stage 6 (learning the graph from text; see `results/official/review_stage0-4/SUMMARY.md`). Its frozen twin is `models/frozen/liminal-4e-reach-s1/`. Provenance is in `ORIGIN.json`.

Training runs should write to `results/official/stage6_*/`. Don't overwrite this folder's `model.pt`; it stays the documented starting point.
