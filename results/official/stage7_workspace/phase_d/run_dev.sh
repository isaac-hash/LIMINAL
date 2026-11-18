#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cat results/official/stage7_workspace/phase_d/commands3.txt | xargs -P 3 -I{} bash -c "{}"
touch results/official/stage7_workspace/phase_d/run_dev.done
