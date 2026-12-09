#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./cloud_common.sh

if [[ ! -x .venv/bin/python || ! -f .env ]]; then
    printf 'Run bash setup_ubuntu.sh to prepare the environment and API key.\n' >&2
    exit 1
fi
CORES=$(cloud_cores)
tmux new-session -d -s fce -c "$PWD" -- flock -n .cloud_runtime.lock \
    .venv/bin/python -u runCEFFCE_TSP.py --workers "$CORES" "$@"
printf 'tmux session fce | workers default %s | attach with: tmux attach -t fce\n' "$CORES"
