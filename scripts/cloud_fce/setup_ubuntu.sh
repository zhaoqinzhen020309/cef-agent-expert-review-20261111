#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./cloud_common.sh

missing=()
for pkg in tmux unzip python3-venv; do
    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -qx 'install ok installed'; then
        missing+=("$pkg")
    fi
done
if ((${#missing[@]})); then
    admin=()
    if ((EUID != 0)); then admin=(sudo); fi
    "${admin[@]}" apt-get update
    "${admin[@]}" apt-get install -y "${missing[@]}"
fi

python3 -m venv .venv
.venv/bin/python -m pip install --index-url "${FCE_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}" -r requirements_fce.txt
if [[ ! -f .env ]]; then
    key=${apikey:-}
    if [[ -z $key ]]; then
        read -rsp 'DeepSeek API key: ' key
        printf '\n'
    fi
    if [[ -z $key || $key == *$'\n'* || $key == *$'\r'* ]]; then
        printf 'A nonempty single-line key is required.\n' >&2
        exit 1
    fi
    (umask 077; set -o noclobber; printf 'apikey=%s\n' "$key" > .env)
    unset key
fi
chmod 600 .env
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_cef_fce.py
.venv/bin/python -B runCEFFCE_TSP.py --dry-run
.venv/bin/python -B runCEFSeedTSPLIB60.py --dry-run
CORES=$(cloud_cores)
printf 'Recommended: .venv/bin/python -u runCEFFCE_TSP.py --workers %s\n' "$CORES"
printf 'Detached: bash start_tmux.sh\n'
