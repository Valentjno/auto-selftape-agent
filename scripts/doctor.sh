#!/usr/bin/env bash
# Run `auto-selftape doctor` using the project .venv when present.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

if [ -x "${ROOT_DIR}/.venv/bin/auto-selftape" ]; then
    exec "${ROOT_DIR}/.venv/bin/auto-selftape" doctor
elif command -v auto-selftape >/dev/null 2>&1; then
    exec auto-selftape doctor
else
    PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m auto_selftape_agent doctor
fi
