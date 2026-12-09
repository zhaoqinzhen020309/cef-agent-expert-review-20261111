#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONUTF8=1
apt=(apt-get)
as_root=()
if (( EUID != 0 )); then
  as_root=(sudo)
fi
# Keep the Ubuntu security suite and replace only the Ubuntu mirror hostname.
for source in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
  if [[ -f "$source" ]]; then
    "${as_root[@]}" sed -i -E \
      's@https?://([a-z][a-z]\.)?(archive|security)\.ubuntu\.com/ubuntu/?@https://mirrors.aliyun.com/ubuntu/@g' \
      "$source"
  fi
done
"${as_root[@]}" "${apt[@]}" update
"${as_root[@]}" "${apt[@]}" install -y python3-venv tmux unzip psmisc util-linux
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check \
  --index-url https://mirrors.aliyun.com/pypi/simple \
  'numpy>=1.26,<3' 'openai>=2.34,<4' httpx 'pytest>=8,<10' radon unidiff dill \
  python-Levenshtein backoff tenacity platformdirs diskcache pyyaml psutil requests \
  python-dotenv rich 'litellm>=1.83,<1.92' 'pandas>=2.2,<3' hydra-core==1.3.2 \
  'anthropic>=1.9,<3' 'google-genai>=2.13,<3' aiofiles
.venv/bin/python -m pytest -q tests/test_baselines_ext_alignment.py
receipt=$(mktemp)
trap 'rm -f -- "$receipt"' EXIT
.venv/bin/python -m cef.baselines_ext.cli --method all --dry-run --eval-external | tee "$receipt"
.venv/bin/python - "$receipt" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()[-1])
assert result['board_origin'] == 's2025_20261127_173405_588226', result
assert result['dev_cases'] == 64
assert set(result['methods']) == {'textgrad', 'gepa', 'shinka'}
assert all(row['external']['count'] == 60 for row in result['methods'].values())
PY
