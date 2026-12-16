"""Hardware probing and initial device selection (pinned interface).

``probe_hardware`` never raises for a missing GPU/torch/ffmpeg: absent
pieces are reported as ``None``/``False`` so ``auto-selftape doctor`` can
always produce a report. Torch is imported lazily so the CLI also works
on machines without the AI extra installed.
"""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal


@dataclass
class HardwareInfo:
    python_version: str
    torch_version: str | None
    cuda_available: bool
    gpu_name: str | None
    vram_mb: int | None
    ffmpeg: bool
    ffprobe: bool
    cpu_count: int
    ram_mb: int | None


def _probe_nvidia_smi() -> tuple[str | None, int | None]:
    """Best-effort GPU name/VRAM from ``nvidia-smi`` (used without torch)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, None
    first = proc.stdout.strip().splitlines()[0]
    name, _, mem = first.partition(",")
    try:
        vram_mb: int | None = int(float(mem.strip()))
    except ValueError:
        vram_mb = None
    return name.strip() or None, vram_mb


def _probe_ram_mb() -> int | None:
    """Total RAM in MiB from /proc/meminfo on Linux, else None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    return int(parts[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def probe_hardware() -> HardwareInfo:
    torch_version: str | None = None
    cuda_available = False
    gpu_name: str | None = None
    vram_mb: int | None = None

    try:
        import torch
    except Exception:
        # A diagnostic probe must survive any broken torch install
        # (missing, partial, or raising at import time), not just ImportError.
        torch = None  # type: ignore[assignment]

    if torch is not None:
        torch_version = str(getattr(torch, "__version__", "")) or None
        try:
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch.cuda.get_device_name(0))
                vram_mb = int(torch.cuda.get_device_properties(0).total_memory) // (1024 * 1024)
        except Exception:
            cuda_available = False
            gpu_name = None
            vram_mb = None

    if not cuda_available:
        smi_name, smi_vram_mb = _probe_nvidia_smi()
        if gpu_name is None:
            gpu_name = smi_name
        if vram_mb is None:
            vram_mb = smi_vram_mb

    return HardwareInfo(
        python_version=platform.python_version(),
        torch_version=torch_version,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        ffmpeg=shutil.which("ffmpeg") is not None,
        ffprobe=shutil.which("ffprobe") is not None,
        cpu_count=os.cpu_count() or 1,
        ram_mb=_probe_ram_mb(),
    )


def _requested_device(config: object) -> str:
    """Extract the requested device ('auto' default) from Settings/dict/None."""
    if config is None:
        return "auto"
    candidate: object = config
    if isinstance(config, dict):
        processing = config.get("processing", config)
        if isinstance(processing, dict):
            candidate = processing.get("device", "auto")
        else:
            candidate = getattr(processing, "device", "auto")
    else:
        processing = getattr(config, "processing", None)
        if processing is not None:
            if isinstance(processing, dict):
                candidate = processing.get("device", "auto")
            else:
                candidate = getattr(processing, "device", "auto")
        elif hasattr(config, "device"):
            candidate = config.device  # type: ignore[attr-defined]
        else:
            candidate = "auto"
    return str(candidate).lower().strip()


def choose_device(config: object, info: HardwareInfo) -> Literal["cuda", "cpu"]:
    """Choose the initial inference device.

    ``config`` may be a ``Settings`` object, a plain object with a
    ``processing.device`` attribute, a dict like
    ``{"processing": {"device": "auto"}}`` (or ``{"device": "cpu"}``), or
    ``None`` (treated as ``"auto"``). ``"auto"`` picks CUDA when available
    and CPU otherwise; an explicit ``"cuda"`` request falls back to CPU
    (documented, never crashes) when CUDA is unavailable. An unknown
    device string raises ``ValueError`` instead of being silently treated
    as ``"auto"`` (the ``Settings`` file path cannot produce one — it is
    ``Literal``-validated — but raw dict configs can).

    This is the *initial* choice only: the CUDA-OOM retry policy (free
    memory, retry at lower resolution, then CPU) lives in the pipeline
    task that owns rendering, which re-checks device availability here.
    """
    requested = _requested_device(config)
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unknown device {requested!r}; expected 'auto', 'cpu' or 'cuda'")
    if requested == "cpu":
        return "cpu"
    return "cuda" if info.cuda_available else "cpu"
