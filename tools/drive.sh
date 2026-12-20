#!/bin/bash
# One call of the experiment driver: run up to $PAR unfinished jobs for ~$BUDGET s each.
# Jobs: lines "condition processor seed" in jobs.txt, in priority order.
cd "$(dirname "$0")/.."
PAR=${PAR:-4}; BUDGET=${BUDGET:-140}; OUT=results/confidence_edges_v2
COMMON="--n-train 4000 --n-valid 400 --n-test 800 --epochs 10 --patience 10 --threads 1 --out $OUT"
n=0
while read c p s; do
  [ -z "$c" ] && continue
  [ -f "$OUT/${c}_${p}_s${s}/result.json" ] && continue
  python3 scripts/conf_exp.py --condition $c --processor $p --seed $s $COMMON --time-budget $BUDGET > /dev/null 2>&1 &
  n=$((n+1)); [ $n -ge $PAR ] && break
done < tools/jobs.txt
wait
done_n=$(ls $OUT/*/result.json 2>/dev/null | wc -l); total=$(grep -c . tools/jobs.txt)
echo "launched=$n finished=$done_n/$total"
for f in $OUT/*/log.txt; do d=$(basename $(dirname $f)); [ -f $OUT/$d/result.json ] && continue; echo "$d: $(grep -E '^\[(epoch|early)' $f | tail -n 1)"; done
