#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
D=results/official/stage7_workspace/phase_c
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u scripts/train_fetch.py --run-name 7C_PL_W2 > $D/7C_PL_W2.log 2>&1 &
python -u scripts/train_fetch.py --run-name 7C_PL_nofetchlab --no-fetch-labels > $D/7C_PL_nofetchlab.log 2>&1 &
python -u scripts/train_fetch.py --run-name 7C_PGs_W2 --processor gin_soft > $D/7C_PGs_W2.log 2>&1 &
wait
touch $D/run_7c.done
