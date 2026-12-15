#!/usr/bin/env bash
# Thin wrapper around `auto-selftape models download`.
# Usage: bash scripts/download_models.sh [MODEL_NAME ...]
# With no arguments it downloads every enabled+verified model in
# models/registry.yaml (currently: modnet).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [ -x ".venv/bin/python" ]; then
    exec .venv/bin/python -m auto_selftape_agent models download "$@"
else
    exec env PYTHONPATH=src python3 -m auto_selftape_agent models download "$@"
fi
