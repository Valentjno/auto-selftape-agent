#!/usr/bin/env bash
# Install auto-selftape-agent into .venv on WSL2 (Ubuntu) and run `doctor`.
#
# NON-NEGOTIABLES:
#   * NEVER install a Linux NVIDIA driver inside WSL. The driver lives on
#     Windows only and is exposed to WSL; this script does not touch it
#     (no apt install of nvidia-driver*, no driver downloads).
#   * NEVER add/mutate apt repositories and never overwrite existing CUDA
#     configuration. The only system packages this script ever mentions
#     are printed as manual instructions for the user.
#   * Python must be >= 3.11 and < 3.13; otherwise stop with a clear message.
#
# Idempotent: safe to re-run. An existing working CUDA PyTorch in .venv is
# kept; torch is installed only if missing/broken (no CUDA), and then it is
# FORCE-reinstalled from the torch index (a plain `pip install` could leave
# an unsuitable CPU torch build claiming to satisfy the requirement). The
# torch wheel index defaults to cu124 and can be overridden with
# TORCH_INDEX_URL. After installation the result is verified: with a GPU
# present (nvidia-smi works) CUDA PyTorch must work or the script fails
# loudly; without a GPU an importable CPU torch is accepted with a warning.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

python_ok() {
    "$1" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 13) else 1)' 2>/dev/null
}

echo "==> Checking python3 (>=3.11, <3.13) ..."
if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 not found in PATH. Install Python 3.11 or 3.12 first." >&2
    exit 1
fi
if ! python_ok python3; then
    echo "ERROR: python3 must be >=3.11 and <3.13; found: $(python3 --version 2>&1)." >&2
    echo "       This script will not add apt repositories or install another Python." >&2
    echo "       Point python3 at a 3.11/3.12 interpreter (e.g. pyenv/uv/python3.12) and re-run." >&2
    exit 1
fi
python3 --version

echo "==> Checking GPU / ffmpeg visibility (informational, never installs drivers) ..."
GPU_PRESENT=0
if command -v nvidia-smi >/dev/null 2>&1; then
    if nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null; then
        GPU_PRESENT=1
    else
        echo "WARNING: nvidia-smi found but querying it failed; CUDA may be unavailable (CPU fallback)."
    fi
else
    echo "WARNING: nvidia-smi not found in WSL. Expected: Windows NVIDIA driver exposed to WSL2."
    echo "         Continuing anyway: CPU fallback will be used if CUDA is unavailable."
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "WARNING: ffmpeg not found. Video features need it. Install manually, e.g.:"
    echo "             sudo apt install ffmpeg"
    echo "         (this script does not run apt)."
fi
if ! command -v ffprobe >/dev/null 2>&1; then
    echo "WARNING: ffprobe not found (usually shipped with the ffmpeg package). Install manually, e.g.:"
    echo "             sudo apt install ffmpeg"
    echo "         (this script does not run apt)."
fi

echo "==> Creating/reusing .venv ..."
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
    if ! python_ok "${ROOT_DIR}/.venv/bin/python"; then
        echo "ERROR: existing .venv uses an unsupported Python ($( "${ROOT_DIR}/.venv/bin/python" --version 2>&1))." >&2
        echo "       Remove it manually (rm -rf .venv) and re-run this script." >&2
        exit 1
    fi
    echo "    Reusing existing .venv ($("${ROOT_DIR}/.venv/bin/python" --version 2>&1))."
elif [ -e "${ROOT_DIR}/.venv" ]; then
    echo "ERROR: .venv exists but has no usable python. Remove it manually (rm -rf .venv) and re-run." >&2
    exit 1
else
    python3 -m venv "${ROOT_DIR}/.venv"
fi

PY="${ROOT_DIR}/.venv/bin/python"
PIP="${ROOT_DIR}/.venv/bin/pip"

echo "==> Upgrading pip ..."
"${PIP}" install --upgrade pip

echo "==> Checking for a working CUDA PyTorch in .venv ..."
if "${PY}" -c 'import torch, torchvision; assert torch.cuda.is_available()' 2>/dev/null; then
    echo "    Working CUDA PyTorch already present; keeping it (no reinstall)."
else
    # Force-reinstall: a plain `pip install torch` can be satisfied by an
    # existing CPU/unsuitable build and silently leave CUDA broken.
    echo "    No working CUDA PyTorch found; force-reinstalling torch/torchvision from: ${TORCH_INDEX_URL}"
    if [ "${GPU_PRESENT}" -eq 0 ]; then
        echo "    WARNING: no GPU detected (nvidia-smi unavailable/failing); the CUDA wheel will"
        echo "             still be installed, but a CPU torch is acceptable on this machine."
    fi
    echo "    (override with e.g. TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 bash scripts/install_wsl.sh)"
    "${PIP}" install --force-reinstall --index-url "${TORCH_INDEX_URL}" torch torchvision
fi

echo "==> Verifying PyTorch after installation ..."
if "${PY}" -c 'import torch, torchvision; assert torch.cuda.is_available()' 2>/dev/null; then
    echo "    CUDA PyTorch verified working."
elif [ "${GPU_PRESENT}" -eq 1 ]; then
    echo "ERROR: a GPU is present (nvidia-smi works) but PyTorch CUDA is still unavailable" >&2
    echo "       after reinstalling from ${TORCH_INDEX_URL}." >&2
    echo "       Check that TORCH_INDEX_URL matches your Windows driver/CUDA capability and" >&2
    echo "       that torch.cuda.is_available() is True in .venv (import torch; print(torch.cuda.is_available()))." >&2
    echo "       This script will not install a Linux NVIDIA driver; fix the Windows driver" >&2
    echo "       exposure to WSL2 or pick a different TORCH_INDEX_URL, then re-run." >&2
    exit 1
elif "${PY}" -c 'import torch, torchvision' 2>/dev/null; then
    echo "WARNING: no GPU detected and PyTorch CUDA is unavailable; continuing with the" >&2
    echo "         importable CPU PyTorch (CPU fallback). The doctor report will show the details." >&2
else
    echo "ERROR: torch/torchvision are still not importable after reinstalling from" >&2
    echo "       ${TORCH_INDEX_URL}. Check the pip output above and your network/index," >&2
    echo "       then re-run this script." >&2
    exit 1
fi

echo "==> Installing project (editable, base + dev) ..."
"${PIP}" install -e ".[dev]"

echo "==> Running doctor ..."
"${ROOT_DIR}/.venv/bin/auto-selftape" doctor

echo "Done. Activate with: source .venv/bin/activate"
