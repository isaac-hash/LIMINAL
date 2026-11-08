# Progress — Explorer 1 (Milestone 4)
Last visited: 2026-11-08T03:38:50Z

- [x] Initialized BRIEFING.md and progress.md
- [x] Inspected DATA/PROSQA/ and generated_ood_data/ datasets
  - ProsQA has 17,886 train, 300 val, 500 test samples. Perfectly balanced 50/50 binary classification. Proof lengths 3 to 6.
  - generated_ood_data/ has 79 few-shot prompt files with 100 positive-only demonstration samples each (zero negative labels).
  - All 55 ontology symbols in ProsQA test/val are 100% contained within train.
- [x] Identified critical adapter defects in `src/data/prontoqa_adapter.py`:
  - Edges emitted as raw numeric node indices ("1 -> 2") instead of entity symbols ("tom -> bompus"), completely disconnecting slot routing from graph topology.
  - Question sentences ("Is Tom a jompus or zhorpus?") fell through regex into fallback opaque hashes (`is_tom_a_jompus_or_zhorpus_`), generating 2,184 unparsed one-off keys that polluted 95% of the vocabulary.
  - Huge fact sequence lengths (165-382 facts per example) due to redundant duplicate facts.
- [x] Verified clean symbolic parsing & extraction:
  - Sequence length reduced by 74% (from 165 down to 43 facts per example).
  - Vocabulary compacted from 2,392 down to 149 tokens.
  - Reachability oracle achieves 100.0% accuracy across all depths.
- [x] Verified curriculum generation across Depths 1, 2, 3:
  - Every ProsQA proof chain cleanly slices into Depth 1 (step 0), Depth 2 (step 1), Depth 3 (step 2) targets.
  - Negative targets are provably unreachable (0/2,300 reachability violations), ensuring perfectly balanced binary ground truth.
- [x] Tested prototype curriculum training (Depth 1 -> Depth 2 -> Depth 3):
  - Initial tests show rapid learning (>90% accuracy on Depth 1, >89% on Depth 2, and Depth 3 jumps from 48% to >73% on small subsets).
- [x] Synthesized final findings into comprehensive handoff.md report.
