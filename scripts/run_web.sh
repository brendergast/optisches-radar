#!/bin/bash
# Startet die Weboberfläche auf Port 8080. Ohne fertige Engine läuft sie ohne Erkennung.
cd "$(dirname "$0")/.."
. scripts/env.sh
ARGS=("$@")
if [ ! -f models/yolox_s_fp16.engine ] && [[ ! " ${ARGS[*]} " =~ " --no-detect " ]]; then
  echo "Keine Engine in models/ – starte ohne Erkennung (Engine: scripts/build_engine.sh)"
  ARGS+=(--no-detect)
fi
exec python3 -m radar.app "${ARGS[@]}"
