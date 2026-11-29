#!/bin/bash
# Stage 7F smokes: the same short schedule for the 3 versions and the always-send control (seed 0, dev data only).
cd /c/Users/user/Desktop/LIMINAL
export OMP_NUM_THREADS=4
O=results/official/stage7_workspace/phase_f/smokes
mkdir -p $O
run() {
  n=$1; v=$2; shift 2
  python -u scripts/train_budgeted.py --version $v "$@" --sup W2 --seed 0 --n-train 4000 --n-valid 300 --epochs 4 \
    --run-name smoke_$n --out-root $O > $O/$n.log 2>&1
}
run separate separate & run shared shared & wait
run trunk trunk & run open separate --send-open & wait
touch $O/done
