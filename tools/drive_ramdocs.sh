#!/bin/bash
# loop resumable chunks until all jobs for the prefix are done
cd "$(dirname "$0")/.."
P=$1; T=${2:-12}
for i in $(seq 1 200); do
  python3 scripts/ramdocs_llm.py run --only "$P" --max-sec 140 --threads $T --budget ${BUDGET:-11} && break
  sleep 2
done
echo DONE $P
