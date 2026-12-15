#!/usr/bin/env bash
# End-to-end demo: doctor -> verify models -> check demo input -> `auto-selftape demo`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
    PY="${ROOT_DIR}/.venv/bin/python"
else
    PY="python3"
    export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

echo "== doctor =="
"${PY}" -m auto_selftape_agent doctor || bash scripts/doctor.sh

echo "== verify models =="
if ! "${PY}" -m auto_selftape_agent models verify; then
    echo "MODNet checkpoint missing or unverified."
    echo "Run: auto-selftape models download modnet   (or bash scripts/download_models.sh)"
    exit 1
fi

echo "== check demo input =="
if ! bash scripts/download_demo.sh; then
    exit 1
fi

echo "== run demo =="
"${PY}" -m auto_selftape_agent demo

echo "Demo outputs:"
echo "  outputs/demo/result.mp4"
echo "  outputs/demo/original.mp4"
echo "  outputs/demo/before_after.png"
echo "  outputs/demo/alpha_preview.mp4"
echo "  outputs/demo/report.json"
echo "  outputs/demo/diagnostics/"
