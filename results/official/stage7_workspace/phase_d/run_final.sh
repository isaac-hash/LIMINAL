#!/bin/bash
cd /c/Users/user/Desktop/LIMINAL
R=results/official/stage7_workspace
P=$R/phase_d; B=$R/phase_b
mkdir -p $P/final
# 1) U dev eval (merged graphs, bs 8) alone first, to avoid the earlier out-of-memory
ls -d $P/7D_U_merged_W1_s?_* | xargs -P 3 -I{} bash -c 'n=$(basename {}); python -u scripts/stage7d_eval.py --run {} --split dev > '$P'/final/dev_$n.log 2>&1'
# 2) test, once per final run
{
ls -d $B/7B_PL_W2_* $P/7D_PL_W2_s[12]_*
ls -d $B/7B_PGs_W2_* $P/7D_PGs_W2_s[12]_*
ls -d $B/7B_B2persist_W1_* $P/7D_B2persist_W1_s[12]_*
ls -d $P/7D_L_nostore_W1_s?_*
ls -d $P/7D_U_merged_W1_s?_*
ls -d $P/7D_aided_transformer_s?_*
} | xargs -P 5 -I{} bash -c 'n=$(basename {}); python -u scripts/stage7d_eval.py --run {} --split test > '$P'/final/test_$n.log 2>&1'
touch $P/final/run_final.done
