#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
if (( $# != 1 )) || [[ ! "$1" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo 'Usage: bash configure_api.sh <API_KEY>' >&2
  exit 2
fi
tmp=$(mktemp .env.XXXXXX)
trap 'rm -f -- "$tmp"' EXIT
printf 'apikey=%s\n' "$1" > "$tmp"
set --
chmod 600 "$tmp"
sync "$tmp"
mv -f -- "$tmp" .env
sync -d .
.venv/bin/python -m cef.baselines_ext.cli --ping-api
