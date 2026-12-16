#!/usr/bin/env bash
# Re-runnable full verification: doctor report + lint + test suite.
# Safe to run repeatedly; writes no project files (pytest/ruff caches aside).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
else
  PY=python3
fi

if ! "$PY" -c "import pytest" >/dev/null 2>&1; then
  echo "ERROR: pytest is not available for $PY." >&2
  echo "Install the environment first:  bash scripts/install_wsl.sh" >&2
  exit 1
fi

echo "==> Doctor"
bash scripts/doctor.sh

echo "==> Ruff (lint + format check)"
"$PY" -m ruff check .
"$PY" -m ruff format --check .

echo "==> Tests"
"$PY" -m pytest -q

echo "==> OK: doctor + lint + tests all passed."
