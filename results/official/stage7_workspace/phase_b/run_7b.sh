#!/bin/bash
# Stage 7B full runs, seed 0, five in parallel (one thread each).
cd /c/Users/user/Desktop/LIMINAL
D=results/official/stage7_workspace/phase_b
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/train_budgeted.py --run-name 7B_PL_W2 --sup W2 > $D/7B_PL_W2.log 2>&1 &
python -u scripts/train_budgeted.py --run-name 7B_PL_W1 --sup W1 > $D/7B_PL_W1.log 2>&1 &
python -u scripts/train_budgeted.py --run-name 7B_PL_W0 --sup W0 > $D/7B_PL_W0.log 2>&1 &
python -u scripts/train_budgeted.py --run-name 7B_PGs_W2 --sup W2 --processor gin_soft > $D/7B_PGs_W2.log 2>&1 &
python -u scripts/train_budgeted.py --run-name 7B_B2persist_W1 --sup W1 --persist > $D/7B_B2persist_W1.log 2>&1 &
wait
touch $D/run_7b.done
