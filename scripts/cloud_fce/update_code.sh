#!/usr/bin/env bash
set -euo pipefail
bundle=${1:?Usage: bash update_code.sh /path/to/cef_code_update.zip}
bundle=$(realpath -- "$bundle")
cd -- "$(dirname -- "$0")"
if [[ ! -x .venv/bin/python ]]; then
    printf 'Run bash setup_ubuntu.sh first.\n' >&2
    exit 1
fi
exec flock -n .cloud_runtime.lock .venv/bin/python -B cloud_update.py "$bundle"
