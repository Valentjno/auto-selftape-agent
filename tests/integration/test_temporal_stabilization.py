"""Integration gate for Task 5: temporal stabilization on the real Pexels clip.

Runs only when the verified MODNet checkpoint and the user-downloaded Pexels
demo video are present locally (both git-ignored); otherwise skips with a
clear reason. Gate (frames 100-129, MODNet photographic at ``max_long_edge``
768, refined alphas): motion-adaptive EMA at strength 0.85 must reduce mask
variation by >= 20% vs refined-raw with mean subject-fraction drift <= 0.02.
(The adaptive step keeps plain-EMA flicker reduction while trusting the raw
matte at genuinely moving edges; measured motion-pixel lag error drops from
0.44 at plain 0.7 to 0.28 -- see the stabilization module docstring.)
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

try:
    import torch
except ImportError:  # pragma: no cover - ai extra missing
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "models" / "modnet_portrait.ckpt"
EXAMPLES_INPUT = REPO_ROOT / "examples" / "input"
CLIP_GLOB = "pexels-7415952*.mp4"
FIRST_FRAME = 100
FRAME_COUNT = 30
GATE_STRENGTH = 0.85


def _require_gate_prerequisites() -> tuple[Path, str]:
    if torch is None:
        pytest.skip("torch not installed (ai extra); temporal gate needs torch")
    if not CHECKPOINT.is_file():
        pytest.skip(
            f"MODNet checkpoint not present at {CHECKPOINT}; "
            "run `auto-selftape models download modnet` first"
        )
    videos = sorted(EXAMPLES_INPUT.glob(CLIP_GLOB)) if EXAMPLES_INPUT.is_dir() else []
    if not videos:
        pytest.skip(
            "Pexels demo clip (pexels-7415952*.mp4) not in examples/input/; "
            "the real-clip temporal gate needs that exact clip"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return videos[0], device


def _clip_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, FIRST_FRAME)
    frames: list[np.ndarray] = []
    try:
        while len(frames) < FRAME_COUNT:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return frames


def test_real_clip_stabilization_gate() -> None:
    from auto_selftape_agent.matting.modnet import MODNetAdapter
    from auto_selftape_agent.refinement.alpha import refine_alpha
    from auto_selftape_agent.segmentation.base import mask_fraction
    from auto_selftape_agent.temporal.stabilization import mask_variation, stabilize_masks

    video, device = _require_gate_prerequisites()
    frames = _clip_frames(video)
    if len(frames) < FRAME_COUNT:
        pytest.skip(f"clip yielded only {len(frames)} frames from frame {FIRST_FRAME}")

    adapter = MODNetAdapter(max_long_edge=768)
    adapter.load(CHECKPOINT, device)
    try:
        refined = [refine_alpha(adapter.predict_alpha(frame, device), frame) for frame in frames]
    finally:
        adapter.unload()

    refined_variation = mask_variation(refined)
    # Sanity band for the current 4K demo clip (frames 100-129 baseline
    # measured 0.0017; other 30-frame windows on this clip measure up to
    # 0.0064). The band only guards against gross breakage (dead/static or
    # garbage mattes); the >=20% reduction + drift asserts below are the gate.
    assert 0.001 < refined_variation < 0.011, f"unexpected baseline {refined_variation}"

    stabilized = list(stabilize_masks(iter(refined), strength=GATE_STRENGTH))
    stabilized_variation = mask_variation(stabilized)
    reduction = 1.0 - stabilized_variation / refined_variation
    drift = float(
        np.mean(
            [
                abs(mask_fraction(s) - mask_fraction(r))
                for s, r in zip(stabilized, refined, strict=True)
            ]
        )
    )

    assert reduction >= 0.20, (
        f"variation reduction {reduction:.1%} < 20% "
        f"({refined_variation:.6f} -> {stabilized_variation:.6f} at strength {GATE_STRENGTH})"
    )
    assert drift <= 0.02, f"subject-fraction drift {drift:.4f} > 0.02"
