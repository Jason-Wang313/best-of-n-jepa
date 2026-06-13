#!/usr/bin/env bash
set -euo pipefail

if command -v python.exe >/dev/null 2>&1; then
  PY=(python.exe)
elif command -v python >/dev/null 2>&1; then
  PY=(python)
elif command -v py >/dev/null 2>&1; then
  PY=(py -3)
elif command -v python3 >/dev/null 2>&1; then
  PY=(python3)
else
  echo "No Python interpreter found on PATH" >&2
  exit 127
fi

PATHSEP="$("${PY[@]}" - <<'PY'
import os
print(os.pathsep)
PY
)"
PATHSEP="${PATHSEP%$'\r'}"
ROOT_DIR="$("${PY[@]}" - <<'PY'
from pathlib import Path
print(Path(".").resolve())
PY
)"
ROOT_DIR="${ROOT_DIR%$'\r'}"
SOURCE_DIR="$ROOT_DIR/src"
DEFAULT_RESULTS_DIR="results/smoke"
export PYTHONPATH="${PYTHONPATH:-}${PATHSEP}$ROOT_DIR${PATHSEP}$SOURCE_DIR"
export LATENT_JEPA_SHADOW_RESULTS_DIR="${LATENT_BON_SMOKE_RESULTS_DIR:-$DEFAULT_RESULTS_DIR}"
if grep -qiE "(microsoft|wsl)" /proc/version 2>/dev/null; then
  export WSLENV="${WSLENV:+$WSLENV:}LATENT_JEPA_SHADOW_RESULTS_DIR"
fi

"${PY[@]}" -m pytest -q
"${PY[@]}" scripts/run_smoke_profile.py
