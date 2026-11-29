#!/bin/bash
# Stage 7F diagnostics after the smokes (same short schedule, seed 0, dev data only):
#   shared_open  shared score, sending always on: is the collapse caused by the send gate?
#   trunk_open   trunk, sending always on: is the halting failure independent of the send gate?
#   sep_c0.1 / sep_c1  separate, higher send cost: do the gates ever close, and at what accuracy?
cd /c/Users/user/Desktop/LIMINAL
export OMP_NUM_THREADS=4
O=results/official/stage7_workspace/phase_f/diag
mkdir -p $O
run() {
  n=$1; v=$2; shift 2
  python -u scripts/train_budgeted.py --version $v "$@" --sup W2 --seed 0 --n-train 4000 --n-valid 300 --epochs 4 \
    --patience 4 --run-name diag_$n --out-root $O > $O/$n.log 2>&1
}
run shared_open shared --send-open & run trunk_open trunk --send-open & wait
run sep_c0.1 separate --send-cost 0.1 & run sep_c1 separate --send-cost 1.0 & wait
touch $O/done
