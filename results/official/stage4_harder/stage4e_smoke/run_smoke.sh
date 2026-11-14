#!/usr/bin/env bash
# Stage 4e smoke: reach probe on/off x seeds 0,1 (4k train, 3 epochs, max agg, random T 4-24)
set -e
cd "$(dirname "$0")/../../../.."
O=results/official/stage4_harder/stage4e_smoke
for s in 0 1; do for w in 0 1; do
  extra=""; [ $w = 1 ] && extra="--set model.reach_probe=true --set official.reach_weight=1.0"
  python -u scripts/train_official.py --seed $s --max-train-samples 4000 --epochs 3 --random-steps 4,24 \
    --set model.aggregation=max --set model.max_reasoning_steps=64 --set official.nll_tie_rel=0.1 $extra \
    --run-name smoke4e_reach${w}_seed$s --out-root $O > $O/smoke4e_reach${w}_seed${s}_console.log 2>&1
  grep -E "epoch|done" $O/smoke4e_reach${w}_seed${s}_console.log
done; done
python -u scripts/stage4_ood_eval.py --tag stage4e_smoke --cells E --runs $O/smoke4e_reach0_seed0_* $O/smoke4e_reach1_seed0_* $O/smoke4e_reach0_seed1_* $O/smoke4e_reach1_seed1_* > $O/stage4e_smoke_grid_console.log 2>&1
cat $O/stage4e_smoke_grid_console.log
