#!/bin/bash
# Follow-up grid (longer budget + activity gate). Lines in tools/jobs_followup.txt:
#   condition processor seed tag epochs [extra args...]
cd "$(dirname "$0")/.."
PAR=${PAR:-4}; BUDGET=${BUDGET:-135}; OUT=results/confidence_edges_followup
mkdir -p $OUT; [ -f $OUT/_raw_4000_400_800.pkl ] || cp results/confidence_edges_v2/_raw_4000_400_800.pkl $OUT/
n=0
while read c p s tag ep extra; do
  [ -z "$c" ] && continue
  [ -f "$OUT/${c}_${p}_s${s}${tag}/result.json" ] && continue
  python3 scripts/conf_exp.py --condition $c --processor $p --seed $s --tag $tag --epochs $ep --patience 100 \
    --n-train 4000 --n-valid 400 --n-test 800 --threads 1 --out $OUT --time-budget $BUDGET $extra > /dev/null 2>&1 &
  n=$((n+1)); [ $n -ge $PAR ] && break
done < tools/jobs_followup.txt
wait
echo "launched=$n finished=$(ls $OUT/*/result.json 2>/dev/null | wc -l)/$(grep -c . tools/jobs_followup.txt)"
for f in $OUT/*/log.txt; do d=$(basename $(dirname $f)); [ -f $OUT/$d/result.json ] && continue; echo "$d: $(grep -E '^\[epoch' $f | tail -n 1)"; done
