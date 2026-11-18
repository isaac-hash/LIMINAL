#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
D=results/official/stage7_workspace/phase_d
python -u scripts/train_stream.py --arch transformer --edge-mask --aux-weight 1.0 --keys ids --lr 1e-3 --seed 0 --run-name 7D_aided_transformer_s0 --out-root $D > $D/aided/transformer_s0.log 2>&1 &
python -u scripts/train_stream.py --arch gru --aux-weight 1.0 --keys ids --lr 1e-3 --seed 0 --run-name 7D_aided_gru_s0 --out-root $D > $D/aided/gru_s0.log 2>&1 &
python -u scripts/train_stream.py --arch entnet --aux-weight 1.0 --keys ids --lr 1e-3 --seed 0 --run-name 7D_aided_entnet_s0 --out-root $D > $D/aided/entnet_s0.log 2>&1 &
wait
touch $D/aided/run_aided.done
