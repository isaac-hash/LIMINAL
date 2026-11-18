#!/bin/bash
# Stage 7E.2: hybrids on the seeds where GIN-max breaks under extra steps (0, 2, 6, 7). 2 jobs at a time.
cd /c/Users/user/Desktop/LIMINAL
for s in 0 2 6 7; do for k in hyb_raw_gru hyb_pair_ln; do echo "$k $s"; done; done | \
  xargs -P 2 -L 1 bash -c 'python -u scripts/train_budgeted.py --processor $0 --sup W2 --seed $1 --run-name 7E_$0_W2_s$1 --out-root results/official/stage7_workspace/phase_e > results/official/stage7_workspace/phase_e/7E_$0_W2_s$1.log 2>&1'
P=results/official/stage7_workspace
RUNS="$(ls -d $P/phase_e/7E_hyb_*_W2_s*_*Z) $(ls -d $P/phase_d/7D_PL_W2_s* $P/phase_d/7D_PGs_W2_s*| grep -E '_s(0|1|2|6|7)_|7B_') $P/phase_b/7B_PL_W2_20261116T150647Z $P/phase_b/7B_PGs_W2_20261116T150647Z"
python -u scripts/stage7e_halting.py --out $P/phase_e/halting_all.json $RUNS > $P/phase_e/halting_all.log 2>&1
python -u scripts/stage7d_depth.py --out $P/phase_e/depth_all.json $RUNS > $P/phase_e/depth_all.log 2>&1
touch $P/phase_e/run_7e.done
