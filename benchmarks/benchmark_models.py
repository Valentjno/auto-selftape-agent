#!/usr/bin/env python
"""Benchmark one matting model's predict loop (honest measured numbers).

Usage (from repo root, venv active):
    python benchmarks/benchmark_models.py [--frames N] [--output-json PATH]

Uses the first frame of the Pexels demo when present, otherwise a
synthetic gradient frame. Warmup frames are excluded from timing.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _get_frame():
    import numpy as np

    demo = (
        REPO
        / "examples"
        / "input"
        / "pexels-4994144-man-sitting-while-talking-hd_720_1280_25fps.mp4"
    )
    if demo.is_file():
        from auto_selftape_agent.video.reader import iter_frames

        return next(iter_frames(demo))
    h, w = 720, 576
    yy, xx = np.mgrid[0:h, 0:w]
    frame = np.stack([(xx % 256), (yy % 256), ((xx + yy) % 256)], axis=2).astype("uint8")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark matting model predict loop")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--image-or-demo", default=None, help="Ignored; demo frame used when present"
    )
    args = parser.parse_args()
    del args.image_or_demo

    import torch

    from auto_selftape_agent.analyzer.router import choose_matting_model
    from auto_selftape_agent.hardware import choose_device, probe_hardware
    from auto_selftape_agent.matting.modnet import MODNetAdapter
    from auto_selftape_agent.model_manager.registry import verify_model
    from auto_selftape_agent.settings import Settings

    settings = Settings()
    device = choose_device(settings, probe_hardware())
    model_name = choose_matting_model(settings, None)
    result = verify_model(model_name)
    if not result.present or result.sha256_ok is not True:
        print(f"checkpoint missing/unverified: {result.detail}")
        print(f"run: auto-selftape models download {model_name}")
        return 1
    adapter = MODNetAdapter(max_long_edge=settings.processing.max_long_edge)
    adapter.load(result.path, device)
    frame = _get_frame()
    # warmup
    for _ in range(3):
        adapter.predict_alpha(frame, device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(args.frames):
        adapter.predict_alpha(frame, device)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    ms_per_frame = elapsed / max(1, args.frames) * 1000.0
    peak_mb = None
    if device == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    out = {
        "model": model_name,
        "device": device,
        "frames": args.frames,
        "ms_per_frame": round(ms_per_frame, 3),
        "fps": round(args.frames / elapsed, 2) if elapsed else 0.0,
        "peak_vram_mb": round(peak_mb, 1) if peak_mb is not None else None,
        "frame_shape": list(frame.shape),
    }
    print(json.dumps(out, indent=2))
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
