# Installation (WSL2 / Ubuntu)

## Steps

```bash
bash scripts/install_wsl.sh
source .venv/bin/activate
auto-selftape doctor
auto-selftape models download modnet
auto-selftape models verify
```

`install_wsl.sh`:

- requires Python **>= 3.11 and < 3.13** (stops with a clear message
  otherwise; it never installs a different Python);
- creates/reuses `.venv`, installs the project editable;
- installs PyTorch from `https://download.pytorch.org/whl/cu124` by
  default — override with `TORCH_INDEX_URL=...` (e.g. a newer CUDA
  index matching your driver);
- force-reinstalls torch when an existing build is broken/CPU-only;
- never installs a Linux NVIDIA driver and never runs apt (manual
  instructions are printed instead), and never mutates apt/CUDA config;
- verifies at the end: with a GPU present, CUDA PyTorch must work.

## ffprobe note

Video probing needs `ffprobe` (shipped with the `ffmpeg` package):

```bash
sudo apt install ffmpeg     # manual step; the install script does not run apt
```

If `ffprobe` is missing, `doctor` reports `ffprobe MISSING` and probing
fails with an actionable error. A static ffprobe build on PATH also
works (the probe parses ffprobe JSON, which is version-agnostic).

## Manual install (alternative)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[ai,dev]"   # torch from PyPI (CPU unless a CUDA index is configured)
```
