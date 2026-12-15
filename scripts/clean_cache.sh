#!/usr/bin/env bash
# Remove Python/tool caches. Never touches models/. Outputs are removed
# only when --outputs is passed explicitly.
set -euo pipefail

REMOVE_OUTPUTS=0
for arg in "$@"; do
    case "${arg}" in
        --outputs) REMOVE_OUTPUTS=1 ;;
        *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

count=0
for d in .pytest_cache .ruff_cache; do
    if [ -d "${d}" ]; then
        rm -rf "${d}"
        count=$((count + 1))
        echo "removed ${d}"
    fi
done

# __pycache__ directories and *.pyc files (never under models/)
while IFS= read -r -d '' f; do
    echo "removed ${f}"
    count=$((count + 1))
done < <(find . -path ./models -prune -o -path ./.venv -prune -o -type d -name __pycache__ -print0)
find . -path ./models -prune -o -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

pyc_count="$(find . -path ./models -prune -o -path ./.venv -prune -o -type f -name '*.pyc' -print 2>/dev/null | wc -l)"
if [ "${pyc_count}" -gt 0 ]; then
    find . -path ./models -prune -o -path ./.venv -prune -o -type f -name '*.pyc' -delete
    count=$((count + pyc_count))
    echo "removed ${pyc_count} .pyc file(s)"
fi

if [ "${REMOVE_OUTPUTS}" -eq 1 ] && [ -d outputs ]; then
    rm -rf outputs
    count=$((count + 1))
    echo "removed outputs/ (--outputs)"
fi

echo "cleaned ${count} item(s)"
