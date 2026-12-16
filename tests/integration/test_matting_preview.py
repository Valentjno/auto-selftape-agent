"""Integration tests for the MODNet adapter (Task 4).

Runs only when the verified checkpoint exists locally
(``models/modnet_portrait.ckpt``, git-ignored -- see Task 3); otherwise the
whole module skips with a clear reason. The real-person test additionally
needs a person video under ``examples/input/`` (git-ignored stock must never
be committed); without one it skips, and the synthetic test still exercises
the full load -> predict -> unload path. Previews are written to ``tmp_path``
or ``outputs/`` only, never into the tracked tree.
"""

from pathlib import Path

import numpy as np
import pytest

try:
    import torch
except ImportError:  # pragma: no cover - ai extra missing
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "models" / "modnet_portrait.ckpt"
EXAMPLES_INPUT = REPO_ROOT / "examples" / "input"


def _checkpoint_or_skip() -> Path:
    if torch is None:
        pytest.skip("torch not installed (ai extra); MODNet integration needs torch")
    if not CHECKPOINT.is_file():
        pytest.skip(
            f"MODNet checkpoint not present at {CHECKPOINT}; "
            "run `auto-selftape models download modnet` first"
        )
    return CHECKPOINT


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _synthetic_portrait() -> np.ndarray:
    """Portrait-like fixture: skin-tone ellipse + hair cap on a flat bg."""
    h, w = 256, 256
    frame = np.full((h, w, 3), (120, 130, 140), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    face = ((xx - 128) / 55.0) ** 2 + ((yy - 120) / 70.0) ** 2 <= 1.0
    hair = ((xx - 128) / 62.0) ** 2 + ((yy - 92) / 58.0) ** 2 <= 1.0
    torso = ((xx - 128) / 85.0) ** 2 + ((yy - 230) / 80.0) ** 2 <= 1.0
    frame[hair] = (60, 40, 25)
    frame[face] = (215, 170, 135)
    frame[torso] = (40, 50, 90)
    return frame


def _real_person_frame() -> np.ndarray | None:
    videos = sorted(EXAMPLES_INPUT.glob("*.mp4")) if EXAMPLES_INPUT.is_dir() else []
    if not videos:
        return None
    from auto_selftape_agent.video.reader import iter_frames

    for frame in iter_frames(videos[0]):
        return frame
    return None


def test_adapter_predicts_on_synthetic_portrait() -> None:
    from auto_selftape_agent.matting.modnet import MODNetAdapter

    adapter = MODNetAdapter(max_long_edge=256)
    adapter.load(_checkpoint_or_skip(), _device())
    try:
        frame = _synthetic_portrait()
        alpha = adapter.predict_alpha(frame, _device())
    finally:
        adapter.unload()

    assert adapter.model is None
    assert alpha.shape == frame.shape[:2]
    assert alpha.dtype == np.float32
    assert float(alpha.min()) >= 0.0
    assert float(alpha.max()) <= 1.0
    # A model that ran must produce *something* non-degenerate on a portrait.
    assert float(alpha.max()) > 0.5


def test_adapter_unload_frees_model_and_blocks_predict() -> None:
    from auto_selftape_agent.matting.modnet import MODNetAdapter

    adapter = MODNetAdapter(max_long_edge=128)
    adapter.load(_checkpoint_or_skip(), _device())
    assert adapter.model is not None
    adapter.unload()
    assert adapter.model is None
    assert adapter._model is None
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict_alpha(np.zeros((64, 64, 3), dtype=np.uint8), _device())


def test_adapter_predicts_on_real_person_frame_and_exports_preview(tmp_path: Path) -> None:
    from auto_selftape_agent.matting.base import export_alpha_preview
    from auto_selftape_agent.matting.modnet import MODNetAdapter
    from auto_selftape_agent.segmentation.base import mask_fraction

    checkpoint = _checkpoint_or_skip()
    frame = _real_person_frame()
    if frame is None:
        pytest.skip(
            "no person video in examples/input/ (download the Pexels demo "
            "7415952 there to enable the real-frame gate)"
        )

    adapter = MODNetAdapter()  # default max_long_edge=768
    adapter.load(checkpoint, _device())
    try:
        alpha = adapter.predict_alpha(frame, _device())
    finally:
        adapter.unload()

    assert alpha.shape == frame.shape[:2]
    assert alpha.dtype == np.float32
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
    fraction = mask_fraction(alpha)
    assert 0.05 <= fraction <= 0.95, f"implausible person fraction {fraction}"

    preview = export_alpha_preview(frame, alpha, tmp_path / "preview.png")
    assert preview.is_file()
    assert preview.stat().st_size > 0
