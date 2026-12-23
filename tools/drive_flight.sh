#!/bin/bash
# run up to 4 pending (processor, split, seed) jobs in parallel, each to completion
cd "$(dirname "$0")/.."
n=0
for p in liminal gine mlp; do for s in 0 1 2 3 4; do for r in 0 1 2; do
  [ -f results/flight_truth/${p}_s${s}_r${r}.json ] && continue
  [ -f /tmp/ft_${p}_${s}_${r}.lock ] && continue
  touch /tmp/ft_${p}_${s}_${r}.lock
  ( python3 scripts/flight_truth.py --processor $p --split $s --seed $r > /tmp/ft_${p}_${s}_${r}.log 2>&1; rm -f /tmp/ft_${p}_${s}_${r}.lock ) &
  n=$((n+1)); [ $n -ge ${MAXJ:-4} ] && break 3
done; done; done
wait
ls results/flight_truth | wc -l
