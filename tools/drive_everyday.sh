#!/bin/bash
# Runs every job line in $JOBS for one time-boxed chunk, in parallel; prints status.
cd "$(dirname "$0")/.."
BUDGET=${BUDGET:-140}
while read -r line; do
  [ -z "$line" ] && continue
  ( python3 scripts/everyday_exp.py $line --time-budget $BUDGET > /tmp/ev_$(echo $line | tr ' /-' '___').log 2>&1; echo "$line -> $?" ) &
done < "$JOBS"
wait
