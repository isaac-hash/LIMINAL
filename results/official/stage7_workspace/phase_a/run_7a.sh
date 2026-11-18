#!/usr/bin/env bash
# Stage 7A (seed 0). Main run + memoryless learned leak probe, then two cheap extras
# (answer-only, and the GIN-max processor swap), then the evaluation of each.
set -u
cd "$(dirname "$0")/../../../.."
R=results/official/stage7_workspace/phase_a
python -u scripts/train_paged.py --run-name 7A_PL_W1 > $R/7A_PL_W1_console.log 2>&1 &
python -u scripts/train_paged.py --run-name 7A_PL_W1_nostore --no-store > $R/7A_PL_W1_nostore_console.log 2>&1 &
wait
python -u scripts/train_paged.py --run-name 7A_PL_W0 --sup W0 > $R/7A_PL_W0_console.log 2>&1 &
python -u scripts/train_paged.py --run-name 7A_PGs_W1 --processor gin_soft > $R/7A_PGs_W1_console.log 2>&1 &
wait
for n in 7A_PL_W1 7A_PL_W1_nostore 7A_PL_W0 7A_PGs_W1; do
  d=$(ls -d $R/${n}_2* | tail -1)
  python -u scripts/stage7_eval.py --run "$d" > $R/${n}_eval.log 2>&1
done
echo "ALL DONE" > $R/run_7a.done
