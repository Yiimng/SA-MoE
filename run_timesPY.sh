#!/usr/bin/env bash
set -euo pipefail

suffix="${1:-}"
if [[ -z "$suffix" ]]; then
  suffix="$(date +'%Y%m%d_%H%M%S')"
fi

log="run_${suffix}.log"

python -u times_exp_snapshot.py 2>&1 | tee "$log"
echo "Started. PID=$!  log=$log"
