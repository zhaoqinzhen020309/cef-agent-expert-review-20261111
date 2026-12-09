#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONUTF8=1
mkdir -p experiments
if tmux has-session -t '=ext-baselines' 2>/dev/null; then
  echo 'ext-baselines is already running.'
  exit 0
fi
tmux new-session -d -s ext-baselines -c "$PWD" \
  'flock -n .cloud_runtime.lock bash -ec ".venv/bin/python -m cef.baselines_ext.cli --method all --run-dir experiments/ext_baselines_s2025 --seed 2025 --workers 16 --eval-external && bash pack_results.sh" >> experiments/ext_baselines_s2025.log 2>&1'
echo 'Log: experiments/ext_baselines_s2025.log'
