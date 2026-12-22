#!/bin/bash
cd "$(dirname "$0")/.."
BUDGET=${BUDGET:-140}
while read -r line; do
  [ -z "$line" ] && continue
  ( python3 scripts/conf_exp.py $line --time-budget $BUDGET > /tmp/cf_$(echo $line | md5sum | cut -c1-8).log 2>&1; echo "$(echo $line | cut -c1-60) -> $?" ) &
done < "$JOBS"
wait
