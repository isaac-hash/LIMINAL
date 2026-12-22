#!/bin/bash
cd "$(dirname "$0")/.."
BUDGET=${BUDGET:-140}
while read -r line; do
  [ -z "$line" ] && continue
  ( python3 scripts/arith_exp.py $line --time-budget $BUDGET >> /tmp/ar_$(echo $line | tr ' -' '__').log 2>&1 ) &
done < "$JOBS"
wait
