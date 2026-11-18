#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
D=results/official/stage7_workspace/phase_d
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cat $D/commands5.txt | xargs -P 7 -I{} bash -c 'n=$(echo "{}" | sed -E "s/.*--run-name ([^ ]+).*/\1/"); {} > '$D'/$n.log 2>&1'
touch $D/run_seeds.done
