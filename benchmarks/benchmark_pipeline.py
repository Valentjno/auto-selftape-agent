#!/usr/bin/env python
"""Benchmark the full pipeline on a trimmed clip (honest measured numbers).

Usage (from repo root, venv active):
    python benchmarks/benchmark_pipeline.py [--frames N] [--input PATH] [--output-json PATH]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEMO_NAME = "pexels-4994144-man-sitting-while-talking-hd_720_1280_25fps.mp4"


def build_trim_command(src: Path, dst: Path, frames: int, *, with_audio: bool = True) -> list[str]:
    """Build the ffmpeg trim command (mirrors cli.py ``_trim_clip``).

    With audio: ``-c:a copy``. Retry without audio: the ``-c:a copy``
    pair is replaced by a standalone ``-an`` (never ``-c:a -an``).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-frames:v",
        str(int(frames)),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ]
    if with_audio:
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-an"]
    cmd.append(str(dst))
    return cmd


def trim_clip(src: Path, dst: Path, frames: int) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_trim_command(src, dst, frames, with_audio=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Retry without audio (e.g. audio ended earlier than video).
        cmd = build_trim_command(src, dst, frames, with_audio=False)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed: {(proc.stderr or '')[-1000:]}")
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark full pipeline")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    from auto_selftape_agent.config import load_preset
    from auto_selftape_agent.rendering.pipeline import run_pipeline
    from auto_selftape_agent.settings import Settings

    if args.input:
        src = Path(args.input)
    else:
        src = REPO / "examples" / "input" / DEMO_NAME
    if not src.is_file():
        print(f"input not found: {src}")
        print("download the Pexels demo manually (see examples/README.md) or pass --input")
        return 1
    work = REPO / "outputs" / "benchmark"
    clip = trim_clip(src, work / "clip.mp4", args.frames)
    bg = work / "default_studio.png"
    settings = Settings()
    start = time.perf_counter()
    report = run_pipeline(clip, work / "benchmark_out.mp4", settings, load_preset("cinematic"), bg)
    elapsed = time.perf_counter() - start
    metrics = {
        "frames_processed": report.frames_processed,
        "elapsed_s": round(elapsed, 3),
        "pipeline_elapsed_s": round(report.elapsed_s, 3),
        "processed_fps": round(report.frames_processed / elapsed, 2) if elapsed else 0.0,
        "device": report.device,
        "model": report.model,
        "input_resolution": list(report.input_resolution),
        "inference_long_edge": report.inference_long_edge,
        "mask_variation": report.mask_variation,
        "empty_mask_ratio": report.empty_mask_ratio,
        "fallbacks": report.fallbacks,
        "warnings": report.warnings,
    }
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
