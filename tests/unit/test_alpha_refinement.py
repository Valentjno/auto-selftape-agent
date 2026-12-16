"""Unit tests for Task 4: refinement, segmentation helpers, analyzer, router, preview.

No checkpoint and no GPU are needed for these tests (synthetic arrays only).
``MODNetAdapter`` import itself must also stay checkpoint-free; loading weights
is covered by ``tests/integration/test_matting_preview.py``.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from auto_selftape_agent.analyzer.background import background_stats
from auto_selftape_agent.analyzer.router import choose_matting_model
from auto_selftape_agent.analyzer.scene import analyze_frame
from auto_selftape_agent.analyzer.subject import subject_stats
from auto_selftape_agent.matting.base import AlphaModel, export_alpha_preview
from auto_selftape_agent.matting.modnet import MODNetAdapter
from auto_selftape_agent.refinement.alpha import refine_alpha
from auto_selftape_agent.refinement.edges import soft_edge_band
from auto_selftape_agent.segmentation.base import mask_fraction, person_mask
from auto_selftape_agent.settings import ModelsSettings, Settings


def _step_alpha(size: int = 64) -> np.ndarray:
    """Hard rectangle: 1 inside, 0.5 on the border ring, 0 outside."""
    alpha = np.zeros((size, size), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0
    alpha[16, 16:48] = 0.5
    alpha[47, 16:48] = 0.5
    alpha[16:48, 16] = 0.5
    alpha[16:48, 47] = 0.5
    return alpha


def _noisy_soft_alpha(size: int = 64) -> np.ndarray:
    """Soft gradient edge with speckle noise in the transition band."""
    rng = np.random.default_rng(0)
    alpha = np.zeros((size, size), dtype=np.float32)
    # Horizontal soft ramp across the middle rows.
    ramp = np.linspace(0.0, 1.0, size, dtype=np.float32)
    alpha[:, :] = ramp[None, :]
    alpha += rng.normal(0.0, 0.25, size=(size, size)).astype(np.float32)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- refinement


def test_refine_preserves_deep_interior_and_exterior_exactly() -> None:
    alpha = _step_alpha()
    refined = refine_alpha(alpha)

    assert refined.dtype == np.float32
    assert refined.shape == alpha.shape
    assert float(refined.min()) >= 0.0
    assert float(refined.max()) <= 1.0
    # Deep interior / far exterior are outside the edge band: untouched.
    assert np.all(refined[24:40, 24:40] == 1.0)
    assert np.all(refined[:8, :] == 0.0)
    assert np.all(refined[:, :8] == 0.0)


def test_refine_softens_hard_step_edge() -> None:
    alpha = _step_alpha()
    refined = refine_alpha(alpha)
    # Pixels adjacent to the step (inside and outside) move toward mid-grey:
    # the one-pixel 0.5 ring becomes a real multi-pixel gradient.
    inside_ring = refined[20, 17]
    outside_ring = refined[20, 15]
    assert inside_ring < 1.0 - 1e-4
    assert outside_ring > 0.0 + 1e-4
    # Max absolute gradient across the step decreases.
    orig_grad = float(np.abs(np.diff(alpha[20, 10:24].astype(np.float64))).max())
    new_grad = float(np.abs(np.diff(refined[20, 10:24].astype(np.float64))).max())
    assert new_grad < orig_grad


def test_refine_smooths_noisy_soft_band() -> None:
    alpha = _noisy_soft_alpha()
    refined = refine_alpha(alpha)
    # Local roughness (mean |horizontal neighbour diff|) inside the band drops.
    band_cols = slice(24, 40)
    orig_rough = float(np.abs(np.diff(alpha[:, band_cols].astype(np.float64), axis=1)).mean())
    new_rough = float(np.abs(np.diff(refined[:, band_cols].astype(np.float64), axis=1)).mean())
    assert new_rough < 0.85 * orig_rough


def test_refine_with_frame_guide_stays_in_range_and_shape() -> None:
    alpha = _step_alpha()
    frame = np.full((64, 64, 3), 128, dtype=np.uint8)
    refined = refine_alpha(alpha, frame)
    assert refined.shape == alpha.shape
    assert refined.dtype == np.float32
    assert float(refined.min()) >= 0.0 and float(refined.max()) <= 1.0
    assert np.all(refined[24:40, 24:40] == 1.0)


def test_refine_rejects_mismatched_frame_shape() -> None:
    with pytest.raises(ValueError):
        refine_alpha(_step_alpha(), np.zeros((32, 32, 3), dtype=np.uint8))


def test_refine_constant_alpha_is_unchanged() -> None:
    for value in (0.0, 1.0):
        alpha = np.full((32, 32), value, dtype=np.float32)
        assert np.array_equal(refine_alpha(alpha), alpha)


def test_soft_edge_band_locates_boundary_only() -> None:
    alpha = _step_alpha()
    band = soft_edge_band(alpha, width_px=3)
    assert band.dtype == bool
    assert band.shape == alpha.shape
    assert band[20, 16]  # on the edge
    assert band[20, 18]  # within width of the edge
    assert not band[32, 32]  # deep interior
    assert not band[2, 2]  # far exterior


def test_soft_edge_band_width_zero_is_pure_soft_pixels() -> None:
    alpha = np.full((16, 16), 0.5, dtype=np.float32)
    alpha[8, 8] = 1.0
    band = soft_edge_band(alpha, width_px=0)
    assert band[0, 0] and not band[8, 8]


# ------------------------------------------------------- segmentation helpers


def test_person_mask_thresholds_to_0_255_uint8() -> None:
    alpha = np.array([[0.0, 0.4, 0.6], [0.9, 0.5, 1.0]], dtype=np.float32)
    mask = person_mask(alpha)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) <= {0, 255}
    # Strict > threshold: the exact 0.5 pixel is background.
    assert mask.tolist() == [[0, 0, 255], [255, 0, 255]]
    mask_lo = person_mask(alpha, threshold=0.3)
    assert mask_lo[0, 1] == 255


def test_mask_fraction_counts_foreground() -> None:
    alpha = np.zeros((10, 10), dtype=np.float32)
    alpha[:5, :] = 1.0
    assert mask_fraction(alpha) == pytest.approx(0.5)
    assert mask_fraction(np.zeros((4, 4), dtype=np.float32)) == 0.0
    assert mask_fraction(np.ones((4, 4), dtype=np.float32)) == 1.0


# ------------------------------------------------------------------- analyzer


def test_analyze_frame_flat_vs_textured() -> None:
    flat = np.full((64, 64, 3), 200, dtype=np.uint8)
    info = analyze_frame(flat)
    assert (info.width, info.height) == (64, 64)
    assert info.mean_luminance == pytest.approx(200.0, abs=1.0)
    assert info.laplacian_variance == pytest.approx(0.0, abs=1e-6)
    assert info.edge_density == pytest.approx(0.0, abs=1e-9)

    rng = np.random.default_rng(1)
    noisy = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    noisy_info = analyze_frame(noisy)
    assert noisy_info.laplacian_variance > info.laplacian_variance
    assert noisy_info.edge_density > 0.2


def test_subject_stats_fraction_and_bbox() -> None:
    alpha = np.zeros((40, 50), dtype=np.float32)
    alpha[10:20, 15:35] = 1.0
    alpha[0, 0] = 0.9  # scattered pixel expands the bbox deterministically
    stats = subject_stats(alpha)
    assert stats.bbox == (0, 0, 35, 20)  # (x0, y0, x1_exclusive, y1_exclusive)
    assert stats.fraction == pytest.approx(201 / 2000)

    empty = subject_stats(np.zeros((10, 10), dtype=np.float32))
    assert empty.bbox is None
    assert empty.fraction == 0.0


def test_background_stats_uses_low_alpha_pixels() -> None:
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 30)
    frame[5:15, 5:15] = (200, 100, 50)
    alpha = np.zeros((20, 20), dtype=np.float32)
    alpha[5:15, 5:15] = 1.0
    stats = background_stats(frame, alpha)
    assert stats.mean_color == pytest.approx((10.0, 20.0, 30.0))
    assert stats.fraction == pytest.approx(0.75)

    all_fg = background_stats(frame, np.ones((20, 20), dtype=np.float32))
    assert all_fg.mean_color is None
    assert all_fg.fraction == 0.0


def test_router_defaults_to_modnet_and_is_deterministic() -> None:
    assert choose_matting_model(Settings()) == "modnet"
    assert (
        choose_matting_model(Settings(models=ModelsSettings(primary_matting="modnet"))) == "modnet"
    )
    assert choose_matting_model(None) == "modnet"
    assert choose_matting_model({"models": {"primary_matting": "modnet"}}) == "modnet"
    # video_info must not change the v0.1.0 decision.
    assert choose_matting_model(Settings(), video_info=object()) == "modnet"
    assert choose_matting_model(Settings(), video_info=object()) == "modnet"


def test_router_unknown_model_raises_value_error() -> None:
    settings = Settings(models=ModelsSettings(primary_matting="vitmatte_s"))
    with pytest.raises(ValueError, match="vitmatte_s"):
        choose_matting_model(settings)


# --------------------------------------------------------------------- preview


def test_export_alpha_preview_creates_three_panel_png(tmp_path: Path) -> None:
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    frame[:, :16] = (200, 60, 30)
    alpha = np.zeros((24, 32), dtype=np.float32)
    alpha[:, :16] = 1.0
    out = tmp_path / "nested" / "preview.png"

    result = export_alpha_preview(frame, alpha, out)

    assert result == out
    assert out.is_file()
    with Image.open(out) as img:
        assert img.size == (96, 24)  # frame | alpha-grey | composite-on-magenta
        assert img.mode == "RGB"
        arr = np.asarray(img)
    # Left panel is the frame, middle is grey alpha, right is magenta composite.
    assert tuple(arr[12, 8]) == (200, 60, 30)
    assert tuple(arr[12, 32 + 8]) == (255, 255, 255)
    assert tuple(arr[12, 64 + 24]) == (255, 0, 255)


def test_export_alpha_preview_rejects_shape_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_alpha_preview(
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.zeros((8, 8), dtype=np.float32),
            tmp_path / "x.png",
        )


# ---------------------------------------------------------------- adapter unit


def test_adapter_rejects_non_fp32_precision() -> None:
    with pytest.raises(NotImplementedError):
        MODNetAdapter(precision="fp16")


def test_adapter_load_typeerror_raises_runtimeerror_weights_only_once(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch", reason="torch extra not installed")

    ckpt = tmp_path / "fake.ckpt"
    ckpt.write_bytes(b"fake")
    calls = []

    def fake_load(*args, **kwargs):
        calls.append((args, kwargs))
        raise TypeError("weights_only keyword not supported (old torch)")

    monkeypatch.setattr(torch, "load", fake_load)
    adapter = MODNetAdapter()
    with pytest.raises(RuntimeError) as ei:
        adapter.load(ckpt, "cpu")
    assert "weights_only" in str(ei.value)
    assert ei.value.__cause__ is not None
    assert len(calls) == 1
    assert calls[0][1].get("weights_only") is True


def test_adapter_predict_before_load_raises() -> None:
    adapter = MODNetAdapter()
    assert adapter.model is None
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict_alpha(np.zeros((64, 64, 3), dtype=np.uint8), "cpu")


def test_adapter_load_missing_checkpoint_raises(tmp_path: Path) -> None:
    adapter = MODNetAdapter()
    with pytest.raises(FileNotFoundError):
        adapter.load(tmp_path / "nope.ckpt", "cpu")


def test_adapter_is_an_alpha_model() -> None:
    adapter: AlphaModel = MODNetAdapter()
    assert adapter.name == "modnet"


def test_segmentation_modnet_reexports_same_adapter_class() -> None:
    from auto_selftape_agent.matting.modnet import MODNetAdapter as MattingAdapter
    from auto_selftape_agent.segmentation.modnet import MODNetAdapter as SegAdapter

    assert SegAdapter is MattingAdapter


def test_predict_person_mask_wraps_alpha_model() -> None:
    from auto_selftape_agent.segmentation.modnet import predict_person_mask

    class _Stub:
        name = "stub"

        def load(self, checkpoint: Path, device: str) -> None: ...

        def predict_alpha(self, frame_rgb: np.ndarray, device: str) -> np.ndarray:
            alpha = np.zeros(frame_rgb.shape[:2], dtype=np.float32)
            alpha[:4, :4] = 1.0
            return alpha

    mask, alpha = predict_person_mask(_Stub(), np.zeros((8, 8, 3), dtype=np.uint8), "cpu")
    assert alpha.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert float(mask_fraction(alpha)) == pytest.approx(0.25)
    assert int(mask.sum()) == 16 * 255
