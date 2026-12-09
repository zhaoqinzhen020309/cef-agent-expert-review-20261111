#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run=experiments/ext_baselines_s2025
.venv/bin/python - "$run" <<'PY'
import json
from pathlib import Path
import sys

for method in ('textgrad', 'gepa', 'shinka'):
    summary = json.loads((Path(sys.argv[1]) / method / 'summary.json').read_bytes())
    if summary['status'] != 'complete' or len(summary['external']['cases']) != 60:
        raise SystemExit(f'{method} is incomplete')
PY
destination=/root/cef_baselines
mkdir -p "$destination"
archive="$destination/ext_baselines_s2025_audit.tar.gz"
temporary=$(mktemp "$destination/.audit.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
tar --exclude=npy_matrices -czf "$temporary" -C experiments ext_baselines_s2025
sync "$temporary"
mv -f -- "$temporary" "$archive"
sync -d "$destination"
sha256sum "$archive"
