#!/usr/bin/env bash
# Stage 4e smoke, part 2: re-train the reach-probe runs with the fixed tie-break
# (valid NLL + reach loss), then grid E on all runs. Control (reach0) runs reused.
set -e
cd "$(dirname "$0")/../../../.."
O=results/official/stage4_harder/stage4e_smoke
for s in 0 1; do
  python -u scripts/train_official.py --seed $s --max-train-samples 4000 --epochs 3 --random-steps 4,24 \
    --set model.aggregation=max --set model.max_reasoning_steps=64 --set official.nll_tie_rel=0.1 \
    --set model.reach_probe=true --set official.reach_weight=1.0 \
    --run-name smoke4e_reach1_seed$s --out-root $O > $O/smoke4e_reach1_seed${s}_console.log 2>&1
  grep -E "epoch|done" $O/smoke4e_reach1_seed${s}_console.log
done
python -u scripts/stage4_ood_eval.py --tag stage4e_smoke --cells E --runs \
  $O/smoke4e_reach0_seed0_*Z $O/smoke4e_reach1_seed0_*Z $O/smoke4e_reach0_seed1_*Z $O/smoke4e_reach1_seed1_*Z \
  $O/superseded_epoch0_selection/smoke4e_reach1_seed0_*Z $O/superseded_epoch0_selection/smoke4e_reach1_seed1_*Z \
  > $O/stage4e_smoke_grid_console.log 2>&1
cat $O/stage4e_smoke_grid_console.log
