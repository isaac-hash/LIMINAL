#!/bin/bash
# Stage 6C: retrained text front end. theta 0.7 (binding), straight-through hard edges from epoch 1, random T 4-48.
# LIMINAL (lr 0.003 as 6B) and soft GIN-max (lr 0.001 as 6B), same front end, seed 0, S1, T2. Valid + synthetic cells only; test untouched.
cd /c/Users/user/Desktop/LIMINAL
O=results/official/stage6_learn_graph/phase_c
C="--entities learned --mentions none --level T2 --sup S1 --theta 0.7 --edge-mode st --st-after 1 --random-steps 4,48 --epochs 4 --patience 2 --seed 0"
python -u scripts/train_text.py $C --processor liminal --lr 0.003 --run-name C6_L --out-root $O > $O/C6_L.log 2>&1 &
python -u scripts/train_text.py $C --processor gin_soft --lr 0.001 --run-name C6_G --out-root $O > $O/C6_G.log 2>&1 &
wait
python -u scripts/stage6b_eval.py --runs $(ls -d $O/C6_L_2*Z $O/C6_G_2*Z) --out $O/c6_eval.json > $O/c6_eval.log 2>&1
touch $O/run_6c.done
