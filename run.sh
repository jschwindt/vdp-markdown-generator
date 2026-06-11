#!/usr/bin/env bash

set -euo pipefail

SCRIPT_PATH="$(dirname "${BASH_SOURCE[@]}")"

if [[ -n "${1:-}" ]]; then
  cd $SCRIPT_PATH

  MAIN_ARGS=("$1")
  if [[ -n "${2:-}" ]]; then
    MAIN_ARGS+=("$2")
  fi

  .venv/bin/python main.py "${MAIN_ARGS[@]}"

  cd /var/www/venganzasdelpasado.com.ar/current
  ./bin/rails runner "Audio.find($1).post.index!"
fi

LAST_AUDIO_ID=$(curl -fsS https://venganzasdelpasado.com.ar/posts/without_content.json | jq -r '.[0].audio_id // empty')
echo "LAST_AUDIO_ID = $LAST_AUDIO_ID"

cd $SCRIPT_PATH
.venv/bin/python main.py "$LAST_AUDIO_ID"

cd /var/www/venganzasdelpasado.com.ar/current
./bin/rails runner "Audio.find($LAST_AUDIO_ID).post.index!"

