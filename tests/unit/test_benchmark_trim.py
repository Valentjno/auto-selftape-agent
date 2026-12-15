"""Benchmark trim-retry command construction (no ffmpeg execution)."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "benchmark_pipeline", REPO / "benchmarks" / "benchmark_pipeline.py"
)
assert _spec is not None and _spec.loader is not None
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)


def test_trim_command_with_audio_copies_audio():
    cmd = bp.build_trim_command(Path("in.mp4"), Path("out.mp4"), 60, with_audio=True)
    assert "-c:a" in cmd and "copy" in cmd
    assert "-an" not in cmd
    assert cmd[-1] == "out.mp4"


def test_trim_retry_command_replaces_audio_copy_with_an():
    cmd = bp.build_trim_command(Path("in.mp4"), Path("out.mp4"), 60, with_audio=False)
    # Valid ffmpeg: -an stands alone, no dangling -c:a / copy pair.
    assert "-an" in cmd
    assert "-c:a" not in cmd
    assert "copy" not in cmd
    assert cmd[-1] == "out.mp4"
    assert "60" in cmd
