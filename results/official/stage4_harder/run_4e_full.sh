#!/usr/bin/env bash
# Stage 4e full: 4d recipe + reachability probe, 3 seeds, official test once per seed,
# then grid A-E, stress cells and ablations per seed.
set -e
cd "$(dirname "$0")/../../.."
O=results/official/stage4_harder
for s in 0 1 2; do
  python -u scripts/train_official.py --seed $s --final-test --random-steps 4,24 --epochs 6 \
    --set model.aggregation=max --set model.max_reasoning_steps=64 --set official.patience=3 \
    --set official.nll_tie_rel=0.1 --set model.reach_probe=true --set official.reach_weight=1.0 \
    --run-name reach_seed$s --out-root $O > $O/reach_seed${s}_console.log 2>&1 || { echo "seed $s FAILED"; exit 1; }
  grep -E "^\[test\]|^\[done\]" $O/reach_seed${s}_console.log
done
RUNS=$(ls -d $O/reach_seed[012]_*Z)
python -u scripts/stage4_ood_eval.py --tag stage4e_reach --cells ABCDE --runs $RUNS > $O/stage4e_reach_grid_console.log 2>&1
python -u $O/stage4e_smoke/stress_eval.py $O/stage4e_reach_stress_results.json $RUNS > $O/stage4e_reach_stress_console.log 2>&1
for r in $RUNS; do echo "== $r"; python scripts/verify_ablations.py stage4_harder/$(basename $r) | grep -v loaded; done
echo ALL DONE
