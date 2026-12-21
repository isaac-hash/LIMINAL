#!/bin/bash
# Noise sweep. Lines in tools/jobs_noise.txt: setting condition processor seed epochs [extra args...]
# setting = rXX_cYY -> --recall 0.XX --c-lo 0.YY, results in results/confidence_edges_noise/<setting>/
cd "$(dirname "$0")/.."
PAR=${PAR:-4}; BUDGET=${BUDGET:-135}; ROOTOUT=results/confidence_edges_noise
n=0
while read st c p s ep extra; do
  [ -z "$st" ] && continue
  out=$ROOTOUT/$st; rec=0.${st:1:2}; clo=0.${st:5:2}
  [ -f "$out/${c}_${p}_s${s}/result.json" ] && continue
  python3 scripts/conf_exp.py --condition $c --processor $p --seed $s --epochs $ep --patience 100 \
    --n-train 4000 --n-valid 400 --n-test 800 --threads 1 --out $out --recall $rec --c-lo $clo \
    --time-budget $BUDGET $extra > /dev/null 2>&1 &
  n=$((n+1)); [ $n -ge $PAR ] && break
done < tools/jobs_noise.txt
wait
echo "launched=$n finished=$(ls $ROOTOUT/*/*/result.json 2>/dev/null | wc -l)/$(grep -c . tools/jobs_noise.txt)"
for f in $ROOTOUT/*/*/log.txt; do d=$(dirname $f); [ -f $d/result.json ] && continue; echo "$(basename $(dirname $d))/$(basename $d): $(grep -E '^\[epoch' $f | tail -n 1)"; done
