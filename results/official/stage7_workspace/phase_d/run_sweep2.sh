#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
D=results/official/stage7_workspace/phase_d
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cat $D/commands4.txt | xargs -P 8 -I{} bash -c 'n=$(echo "{}" | sed -E "s/.*--run-name ([^ ]+).*/\1/"); {} > '$D'/sweep2/$n.log 2>&1'
touch $D/run_sweep2.done
