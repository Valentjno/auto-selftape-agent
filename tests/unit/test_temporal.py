"""Unit tests for Task 5: temporal stabilization (EMA smoothing + flicker metric).

No checkpoint and no GPU are needed: synthetic alpha sequences only.
The real-clip gate lives in ``tests/integration/test_temporal_stabilization.py``.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from auto_selftape_agent.settings import (
    ProcessingSettings,
    Settings,
    load_settings,
    save_settings,
)
from auto_selftape_agent.temporal.stabilization import mask_variation, stabilize_masks

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "config" / "user_settings.example.yaml"


def _field(value: float, shape: tuple[int, int] = (8, 8)) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def _alternating_checkerboard(frames: int = 40, size: int = 8) -> list[np.ndarray]:
    """0.2/0.8 checkerboard alpha, spatially inverted every frame."""
    yy, xx = np.mgrid[0:size, 0:size]
    even = ((xx + yy) % 2 == 0).astype(np.float32)
    board_a = np.where(even > 0, 0.8, 0.2).astype(np.float32)
    board_b = np.where(even > 0, 0.2, 0.8).astype(np.float32)
    return [board_a if t % 2 == 0 else board_b for t in range(frames)]


# ------------------------------------------------------------ flicker reduction


def test_stabilization_reduces_alternating_flicker_and_preserves_mean() -> None:
    raw = _alternating_checkerboard(frames=40)
    before = mask_variation(raw)
    assert before == pytest.approx(0.6)

    stabilized = list(stabilize_masks(iter(raw), strength=0.5))

    assert len(stabilized) == len(raw)
    after = mask_variation(stabilized)
    assert after < 0.5 * before
    raw_mean = float(np.mean([float(a.mean()) for a in raw]))
    out_mean = float(np.mean([float(a.mean()) for a in stabilized]))
    assert abs(out_mean - raw_mean) <= 0.02


def test_stabilization_outputs_float32_clipped_to_unit_range() -> None:
    raw = [_field(1.2), _field(-0.3), _field(0.5)]
    out = list(stabilize_masks(iter(raw), strength=0.0))
    for frame in out:
        assert frame.dtype == np.float32
        assert float(frame.min()) >= 0.0
        assert float(frame.max()) <= 1.0
    assert float(out[0][0, 0]) == pytest.approx(1.0)
    assert float(out[1][0, 0]) == pytest.approx(0.0)


def test_stabilization_ema_path_dtype_and_step_mean_preservation() -> None:
    # Asymmetric step sequence (unlike the symmetric checkerboard above):
    # the EMA output must stay float32/in-range on the blended path AND
    # preserve the overall mean while tracking the step.
    raw = [_field(0.2) for _ in range(20)] + [_field(0.8) for _ in range(20)]
    out = list(stabilize_masks(iter(raw), strength=0.5))
    assert len(out) == len(raw)
    for frame in out:
        assert frame.dtype == np.float32
        assert float(frame.min()) >= 0.0
        assert float(frame.max()) <= 1.0
    raw_mean = float(np.mean([float(a.mean()) for a in raw]))
    out_mean = float(np.mean([float(a.mean()) for a in out]))
    assert abs(out_mean - raw_mean) <= 0.02
    # Tracking: by the end of the high plateau the EMA has converged.
    assert float(out[-1][0, 0]) == pytest.approx(0.8, abs=0.01)


def test_adaptive_smoothing_tracks_moving_edge_with_less_lag_than_plain_ema() -> None:
    # A hard square translating 3 px/frame: plain EMA at high strength trails
    # the leading/trailing edges (the visible shadow on a moving face). The
    # motion-adaptive step must stay much closer to the raw matte exactly at
    # the moving-edge pixels.
    from auto_selftape_agent.temporal.smoothing import _ema_step

    def _square(x0: int) -> np.ndarray:
        a = np.zeros((32, 96), dtype=np.float32)
        a[10:22, x0 : x0 + 10] = 1.0
        return a

    raw = [_square(4 + 3 * t) for t in range(20)]
    adaptive = list(stabilize_masks(iter(raw), strength=0.85))
    plain: list[np.ndarray] = []
    prev = None
    for a in raw:
        prev = a if prev is None else _ema_step(prev, a, 0.85)
        plain.append(prev)

    def _motion_mad(stab: list[np.ndarray]) -> float:
        errs = []
        for t in range(1, len(raw)):
            motion = np.abs(raw[t] - raw[t - 1]) > 0.3
            errs.append(float(np.abs(stab[t] - raw[t])[motion].mean()))
        return float(np.mean(errs))

    assert _motion_mad(adaptive) < 0.7 * _motion_mad(plain)


def test_stabilization_does_not_mutate_inputs() -> None:
    raw = [_field(0.2), _field(0.8), _field(0.2)]
    snapshot = [a.copy() for a in raw]
    list(stabilize_masks(iter(raw), strength=0.5))
    for original, before in zip(raw, snapshot, strict=True):
        assert np.array_equal(original, before)


# ------------------------------------------------------------------- strength


def test_strength_zero_is_exact_passthrough() -> None:
    raw = [_field(0.1), _field(0.9), _field(0.4)]
    out = list(stabilize_masks(iter(raw), strength=0.0))
    assert len(out) == len(raw)
    for got, want in zip(out, raw, strict=True):
        assert got.dtype == np.float32
        assert np.array_equal(got, want)


def test_strength_one_holds_first_frame_constant() -> None:
    first = _field(0.3)
    raw = [first, _field(0.9), _field(0.0)]
    out = list(stabilize_masks(iter(raw), strength=1.0))
    for frame in out:
        assert np.array_equal(frame, first)


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_strength_outside_unit_interval_raises(strength: float) -> None:
    with pytest.raises(ValueError, match="strength"):
        stabilize_masks(iter([_field(0.5)]), strength=strength)


def test_invalid_strength_raises_without_consuming_input() -> None:
    consumed: list[int] = []

    def source():
        for i in range(3):
            consumed.append(i)
            yield _field(0.5)

    with pytest.raises(ValueError, match="strength"):
        stabilize_masks(source(), strength=1.5)
    assert consumed == []


# -------------------------------------------------------------- streaming shape


def test_single_frame_passthrough() -> None:
    raw = _field(0.42)
    out = list(stabilize_masks(iter([raw]), strength=0.5))
    assert len(out) == 1
    assert np.array_equal(out[0], raw)


def test_empty_iterator_yields_nothing() -> None:
    assert list(stabilize_masks(iter([]), strength=0.5)) == []


def test_stabilization_is_lazy_and_streams_in_order() -> None:
    consumed: list[int] = []

    def source():
        for i in itertools.count():
            consumed.append(i)
            yield _field(0.2 if i % 2 == 0 else 0.8)

    stabilized = stabilize_masks(source(), strength=0.5)
    three = list(itertools.islice(stabilized, 3))
    assert len(three) == 3
    # Exactly one source frame per output: nothing materialized ahead.
    assert consumed == [0, 1, 2]


def test_stabilization_surfaces_source_errors_after_prefix() -> None:
    def source():
        yield _field(0.2)
        yield _field(0.8)
        raise RuntimeError("source died")

    stabilized = stabilize_masks(source(), strength=0.5)
    assert len(list(itertools.islice(stabilized, 2))) == 2
    with pytest.raises(RuntimeError, match="source died"):
        next(stabilized)


def test_shape_mismatch_mid_stream_raises() -> None:
    raw = [_field(0.2, (8, 8)), _field(0.4, (8, 8)), _field(0.6, (4, 4))]
    stabilized = stabilize_masks(iter(raw), strength=0.5)
    assert next(stabilized).shape == (8, 8)
    assert next(stabilized).shape == (8, 8)
    with pytest.raises(ValueError, match="shape"):
        next(stabilized)


def test_non_2d_alpha_raises() -> None:
    with pytest.raises(ValueError, match="2D"):
        list(stabilize_masks(iter([np.zeros((4, 4, 3), dtype=np.float32)]), strength=0.5))


def test_yielded_frames_are_independent_copies() -> None:
    raw = [_field(0.2), _field(0.8)]
    stabilized = stabilize_masks(iter(raw), strength=1.0)
    first = next(stabilized)
    first[:] = 0.99  # caller mutation must not corrupt the held state
    second = next(stabilized)
    assert float(second[0, 0]) == pytest.approx(0.2)


# --------------------------------------------------------------- mask_variation


def test_mask_variation_hand_computed_value() -> None:
    a = np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    b = np.array([[1.0, 1.0], [0.5, 0.0]], dtype=np.float32)
    c = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    # |a-b| mean = (1+0+0+0.5)/4 = 0.375; |b-c| mean = (0+1+0.5+0)/4 = 0.375
    # overall mean over both pairs/pixels = (1.5 + 1.5) / 8 = 0.375
    assert mask_variation([a, b, c]) == pytest.approx(0.375)


def test_mask_variation_empty_and_single_frame_are_zero() -> None:
    assert mask_variation([]) == 0.0
    assert mask_variation([_field(0.7)]) == 0.0


def test_mask_variation_streams_without_materializing() -> None:
    def source():
        yield _field(0.25)
        yield _field(0.75)

    assert mask_variation(source()) == pytest.approx(0.5)


def test_mask_variation_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        mask_variation([_field(0.2, (8, 8)), _field(0.4, (4, 8))])


# --------------------------------------------------------------------- settings


def test_example_yaml_loads_with_temporal_strength_default() -> None:
    settings = load_settings(EXAMPLE)
    # Motion-adaptive ruling: default 0.85 (real-clip: -25% variation with
    # far less moving-edge lag than plain EMA 0.7 -- see stabilization module).
    assert settings.processing.temporal_strength == pytest.approx(0.85)


def test_temporal_strength_explicit_value_round_trips(tmp_path: Path) -> None:
    settings = Settings(processing=ProcessingSettings(temporal_strength=0.7))
    target = tmp_path / "user_settings.yaml"
    save_settings(settings, target)
    assert load_settings(target).processing.temporal_strength == pytest.approx(0.7)
    # Old YAMLs (no temporal_strength key) still load with the pydantic default.
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("processing:\n  max_long_edge: 512\n", encoding="utf-8")
    loaded = load_settings(legacy)
    assert loaded.processing.temporal_strength == pytest.approx(0.85)
    assert loaded.processing.max_long_edge == 512


@pytest.mark.parametrize("value", [1.5, -0.1])
def test_temporal_strength_validation_rejects_out_of_range(value: float) -> None:
    with pytest.raises(ValidationError):
        ProcessingSettings(temporal_strength=value)
