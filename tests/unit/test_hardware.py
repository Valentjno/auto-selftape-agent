import sys

import pytest

from auto_selftape_agent.hardware import HardwareInfo, choose_device, probe_hardware
from auto_selftape_agent.settings import ProcessingSettings, Settings


def _info(cuda_available: bool) -> HardwareInfo:
    return HardwareInfo(
        python_version="3.12.9",
        torch_version="2.6.0+cu124",
        cuda_available=cuda_available,
        gpu_name="Fake GPU" if cuda_available else None,
        vram_mb=6144 if cuda_available else None,
        ffmpeg=True,
        ffprobe=True,
        cpu_count=8,
        ram_mb=16000,
    )


def test_probe_hardware_types_and_ranges() -> None:
    info = probe_hardware()

    assert isinstance(info.python_version, str) and info.python_version.startswith("3.")
    assert info.torch_version is None or isinstance(info.torch_version, str)
    assert isinstance(info.cuda_available, bool)
    assert info.gpu_name is None or isinstance(info.gpu_name, str)
    assert info.vram_mb is None or (isinstance(info.vram_mb, int) and info.vram_mb > 0)
    assert isinstance(info.ffmpeg, bool)
    assert isinstance(info.ffprobe, bool)
    assert isinstance(info.cpu_count, int) and info.cpu_count >= 1
    assert info.ram_mb is None or (isinstance(info.ram_mb, int) and info.ram_mb > 0)
    if info.cuda_available:
        assert info.gpu_name
        assert info.vram_mb


def test_probe_hardware_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    # sys.modules["torch"] = None makes `import torch` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )

    info = probe_hardware()

    assert info.torch_version is None
    assert info.cuda_available is False
    assert info.gpu_name is None
    assert info.vram_mb is None
    assert info.ffmpeg is True
    assert info.ffprobe is False


def test_choose_device_auto_prefers_cuda() -> None:
    assert choose_device(Settings(), _info(cuda_available=True)) == "cuda"
    assert choose_device(Settings(), _info(cuda_available=False)) == "cpu"


def test_choose_device_explicit_cpu_and_cuda_fallback() -> None:
    cpu_settings = Settings(processing=ProcessingSettings(device="cpu"))
    assert choose_device(cpu_settings, _info(cuda_available=True)) == "cpu"

    cuda_settings = Settings(processing=ProcessingSettings(device="cuda"))
    assert choose_device(cuda_settings, _info(cuda_available=True)) == "cuda"
    # Requested CUDA but unavailable -> documented CPU fallback.
    assert choose_device(cuda_settings, _info(cuda_available=False)) == "cpu"


def test_choose_device_accepts_dict_and_none() -> None:
    assert choose_device({"processing": {"device": "cpu"}}, _info(True)) == "cpu"
    assert choose_device({"processing": {"device": "auto"}}, _info(True)) == "cuda"
    assert choose_device({"device": "cpu"}, _info(True)) == "cpu"
    assert choose_device(None, _info(True)) == "cuda"
    assert choose_device(None, _info(False)) == "cpu"


def test_choose_device_unknown_string_raises() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        choose_device({"device": "cdu"}, _info(cuda_available=True))


def test_probe_hardware_survives_broken_torch_import(monkeypatch: pytest.MonkeyPatch) -> None:
    # A torch install that raises a non-ImportError at import time must not
    # crash the diagnostic probe.
    import importlib.abc

    class _BrokenFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):  # noqa: ANN001, ANN201
            if name == "torch":
                raise RuntimeError("broken torch install")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BrokenFinder(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    info = probe_hardware()

    assert info.torch_version is None
    assert info.cuda_available is False
