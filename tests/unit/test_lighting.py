"""Unit tests for procedural lighting + apply_look orchestration (Task 6)."""

from pathlib import Path

import numpy as np
import pytest

from auto_selftape_agent.compositing.blend import composite
from auto_selftape_agent.compositing.color_match import match_subject_color
from auto_selftape_agent.config import load_preset
from auto_selftape_agent.lighting import apply_look
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.lighting.key_fill import apply_key_fill, kelvin_to_gains
from auto_selftape_agent.lighting.rim_light import apply_rim_light
from auto_selftape_agent.lighting.shadows import apply_shadow
from auto_selftape_agent.lighting.vignette import apply_spotlight, apply_vignette

H, W = 64, 128


def _uniform(value: int, h: int = H, w: int = W) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _rect_alpha(h: int = H, w: int = W, inset: int = 16) -> np.ndarray:
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[inset:-inset, inset:-inset] = 1.0
    return alpha


def _luma(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


# ---------------------------------------------------------------------------
# Identity at zero (hard pinned property)
# ---------------------------------------------------------------------------


def test_each_lighting_knob_at_zero_is_exact_identity() -> None:
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    bg = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    alpha = _rect_alpha()

    np.testing.assert_array_equal(
        apply_key_fill(frame, alpha, LookConfig(key_light_strength=0.0, fill_light_strength=0.0)),
        frame,
    )
    np.testing.assert_array_equal(
        apply_rim_light(frame, alpha, LookConfig(rim_light_strength=0.0)), frame
    )
    np.testing.assert_array_equal(apply_shadow(bg, alpha, LookConfig(shadow_opacity=0.0)), bg)
    np.testing.assert_array_equal(apply_vignette(frame, LookConfig(vignette_strength=0.0)), frame)
    np.testing.assert_array_equal(apply_spotlight(frame, LookConfig(spotlight_strength=0.0)), frame)
    np.testing.assert_array_equal(match_subject_color(frame, bg, alpha, 0.0), frame)


def test_apply_look_all_zero_is_pure_composite_exact() -> None:
    frame = _uniform(120)
    bg = _uniform(180)
    alpha = _rect_alpha()
    look = LookConfig(
        dramatic_intensity=100,
        key_light_strength=0.0,
        fill_light_strength=0.0,
        rim_light_strength=0.0,
        shadow_opacity=0.0,
        spotlight_strength=0.0,
        vignette_strength=0.0,
        background_blur=0.0,
        subject_color_match=0.0,
        edge_background_blend=0.0,
        color_temperature_kelvin=5600,
    )
    np.testing.assert_array_equal(apply_look(frame, bg, alpha, look), composite(frame, bg, alpha))


def test_apply_look_edge_blend_pulls_fringe_toward_chosen_background() -> None:
    # Bright original frame (240) over a dark chosen background (30): plain
    # compositing leaves a bright fringe at the soft alpha edge. With edge
    # repair the fringe pixel is pulled toward the background colour, while
    # fully-opaque interior and fully-transparent exterior stay exact.
    frame = _uniform(240)
    bg = _uniform(30)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[:, 64:] = 1.0
    alpha[:, 63] = 0.5  # single soft edge column
    base = dict(
        key_light_strength=0.0,
        fill_light_strength=0.0,
        rim_light_strength=0.0,
        shadow_opacity=0.0,
        spotlight_strength=0.0,
        vignette_strength=0.0,
        background_blur=0.0,
        subject_color_match=0.0,
        color_temperature_kelvin=5600,
    )
    plain = composite(frame, bg, alpha)
    repaired = apply_look(frame, bg, alpha, LookConfig(edge_background_blend=1.0, **base))

    assert int(repaired[H // 2, 63, 0]) < int(plain[H // 2, 63, 0])
    assert int(repaired[H // 2, 80, 0]) == 240  # interior exact
    assert int(repaired[H // 2, 10, 0]) == 30  # exterior exact


def test_rim_light_tint_adapts_to_dark_background() -> None:
    frame = _uniform(128)
    alpha = _rect_alpha()
    look = LookConfig(rim_light_strength=1.0, light_direction="left")
    warm_only = apply_rim_light(frame, alpha, look)
    adapted = apply_rim_light(frame, alpha, look, background_rgb=_uniform(30))

    # Same edge pixel: bg-adapted rim is dimmer/less reflective on dark bg.
    assert int(adapted[32, 17, 0]) < int(warm_only[32, 17, 0])
    # Deep interior still exact.
    np.testing.assert_array_equal(adapted[32, 64], frame[32, 64])


def test_apply_look_kelvin_5600_identity_on_subject() -> None:
    frame = _uniform(120)
    bg = _uniform(180)
    alpha = np.ones((H, W), dtype=np.float32)
    look = LookConfig(
        key_light_strength=0.0,
        fill_light_strength=0.0,
        rim_light_strength=0.0,
        shadow_opacity=0.0,
        spotlight_strength=0.0,
        vignette_strength=0.0,
        background_blur=0.0,
        subject_color_match=0.0,
        color_temperature_kelvin=5600,
    )
    np.testing.assert_array_equal(apply_look(frame, bg, alpha, look), frame)


# ---------------------------------------------------------------------------
# Key / fill light
# ---------------------------------------------------------------------------


def test_key_light_left_brightens_left_more_than_right() -> None:
    frame = _uniform(120)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=0.0, light_direction="left"),
    )
    orig, new = _luma(frame), _luma(out)
    left_delta = float(new[:, : W // 2].mean() - orig[:, : W // 2].mean())
    right_delta = float(new[:, W // 2 :].mean() - orig[:, W // 2 :].mean())
    assert left_delta > 0
    assert left_delta > right_delta
    assert right_delta < 0


def test_key_light_right_is_opposite() -> None:
    frame = _uniform(120)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=0.0, light_direction="right"),
    )
    orig, new = _luma(frame), _luma(out)
    left_delta = float(new[:, : W // 2].mean() - orig[:, : W // 2].mean())
    right_delta = float(new[:, W // 2 :].mean() - orig[:, W // 2 :].mean())
    assert right_delta > left_delta
    assert left_delta < 0


def test_key_light_high_brightens_top_more_than_bottom() -> None:
    frame = _uniform(120)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=0.0, light_direction="high"),
    )
    orig, new = _luma(frame), _luma(out)
    top_delta = float(new[: H // 2].mean() - orig[: H // 2].mean())
    bottom_delta = float(new[H // 2 :].mean() - orig[H // 2 :].mean())
    assert top_delta > bottom_delta
    assert top_delta > 0


def test_key_light_frontal_centre_brightens_more_than_corners() -> None:
    frame = _uniform(120)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=0.0, light_direction="frontal"),
    )
    centre_delta = float(out[28:36, 60:68].astype(np.float64).mean() - 120)
    corner_delta = float(out[0:8, 0:8].astype(np.float64).mean() - 120)
    assert centre_delta > corner_delta
    assert centre_delta > 0


def test_key_light_amplitude_bounded_to_35_percent() -> None:
    frame = _uniform(200)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=0.0, light_direction="left"),
    ).astype(np.float64)
    assert float(out.max()) <= 200 * 1.35 + 1
    assert float(out.min()) >= 200 * 0.65 - 1


def test_fill_light_adds_uniform_lift() -> None:
    frame = _uniform(100)
    alpha = np.ones((H, W), dtype=np.float32)
    out = apply_key_fill(frame, alpha, LookConfig(key_light_strength=0.0, fill_light_strength=1.0))
    assert float(out.astype(np.float64).mean()) > 100.0
    # Lift is uniform across the subject.
    assert float(out[:, :8].astype(np.float64).mean()) == pytest.approx(
        float(out[:, -8:].astype(np.float64).mean())
    )


def test_key_fill_weighted_by_alpha_background_untouched() -> None:
    frame = _uniform(100)
    alpha = _rect_alpha()
    out = apply_key_fill(
        frame,
        alpha,
        LookConfig(key_light_strength=1.0, fill_light_strength=1.0, light_direction="left"),
    )
    # Far outside the subject (alpha=0): exact original pixels.
    np.testing.assert_array_equal(out[0:4, 0:4], frame[0:4, 0:4])


# ---------------------------------------------------------------------------
# Rim light
# ---------------------------------------------------------------------------


def test_rim_light_only_near_edge_band() -> None:
    frame = _uniform(100)
    alpha = _rect_alpha(inset=16)
    out = apply_rim_light(frame, alpha, LookConfig(rim_light_strength=1.0, light_direction="left"))
    # Just inside the left edge of the subject: brightened (warm: R rises most).
    edge_px = out[32, 17].astype(int)
    assert int(edge_px[0]) > 100
    assert int(edge_px[0]) >= int(edge_px[2])
    # Directional: the light-facing (left) edge gets more rim than the
    # symmetric right edge — a flipped directional factor would fail this.
    assert int(out[32, 17, 0]) > int(out[32, 110, 0])
    # Deep interior: unchanged exactly.
    np.testing.assert_array_equal(out[32, 64], frame[32, 64])
    np.testing.assert_array_equal(out[20:44, 48:80], frame[20:44, 48:80])
    # Outside the subject: unchanged.
    np.testing.assert_array_equal(out[32, 10], frame[32, 10])


# ---------------------------------------------------------------------------
# Shadow
# ---------------------------------------------------------------------------


def test_shadow_darkens_opposite_side_of_left_light() -> None:
    bg = _uniform(180)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:44, 48:80] = 1.0
    look = LookConfig(shadow_opacity=1.0, shadow_blur=2, light_direction="left")
    out = apply_shadow(bg, alpha, look).astype(int)
    right_near = int(out[32, 82, 0])  # 2px right of subject edge (shadow side)
    left_near = int(out[32, 45, 0])  # 3px left of subject edge (light side)
    assert right_near < 180
    assert right_near < left_near


def test_shadow_does_not_double_darken_subject_area() -> None:
    bg = _uniform(180)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:44, 48:80] = 1.0
    out = apply_shadow(
        bg, alpha, LookConfig(shadow_opacity=1.0, shadow_blur=4, light_direction="left")
    )
    # Under the subject the (1-alpha) factor zeroes the shadow map.
    np.testing.assert_array_equal(out[32, 64], bg[32, 64])


def test_shadow_right_light_offsets_left() -> None:
    bg = _uniform(180)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:44, 48:80] = 1.0
    out = apply_shadow(
        bg, alpha, LookConfig(shadow_opacity=1.0, shadow_blur=2, light_direction="right")
    ).astype(int)
    left_near = int(out[32, 45, 0])
    right_near = int(out[32, 82, 0])
    assert left_near < right_near


# ---------------------------------------------------------------------------
# Vignette / spotlight
# ---------------------------------------------------------------------------


def test_vignette_corners_darker_than_centre() -> None:
    img = _uniform(180)
    out = apply_vignette(img, LookConfig(vignette_strength=1.0))
    corner = float(out[0:8, 0:8].astype(np.float64).mean())
    centre = float(out[28:36, 60:68].astype(np.float64).mean())
    assert corner < centre
    assert int(out[H // 2, W // 2, 0]) == 180  # centre factor is exactly 1


def test_spotlight_centre_brighter_than_corners() -> None:
    img = _uniform(180)
    out = apply_spotlight(img, LookConfig(spotlight_strength=1.0))
    corner = float(out[0:8, 0:8].astype(np.float64).mean())
    centre = float(out[28:36, 60:68].astype(np.float64).mean())
    assert centre > 180
    assert centre > corner


# ---------------------------------------------------------------------------
# Colour temperature (kelvin gains)
# ---------------------------------------------------------------------------


def test_kelvin_5600_is_exactly_identity_gains() -> None:
    assert kelvin_to_gains(5600) == (1.0, 1.0, 1.0)


def test_kelvin_warm_and_cool_direction() -> None:
    r_w, g_w, b_w = kelvin_to_gains(3200)
    assert r_w > 1.0 > b_w
    r_c, g_c, b_c = kelvin_to_gains(8000)
    assert b_c > 1.0 > r_c


def test_kelvin_invalid_raises() -> None:
    with pytest.raises(ValueError):
        kelvin_to_gains(0)
    with pytest.raises(ValueError):
        kelvin_to_gains(-100)


def test_apply_look_warm_kelvin_shifts_subject_redder() -> None:
    frame = _uniform(120)
    bg = _uniform(120)
    alpha = np.ones((H, W), dtype=np.float32)
    look = LookConfig(
        key_light_strength=0.0,
        fill_light_strength=0.0,
        rim_light_strength=0.0,
        shadow_opacity=0.0,
        spotlight_strength=0.0,
        vignette_strength=0.0,
        subject_color_match=0.0,
        color_temperature_kelvin=3200,
    )
    out = apply_look(frame, bg, alpha, look)[32, 64].astype(int)
    assert int(out[0]) > 120 > int(out[2])


# ---------------------------------------------------------------------------
# Subject colour match
# ---------------------------------------------------------------------------


def test_color_match_shifts_subject_toward_background_ambient() -> None:
    frame = _uniform(100)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:] = (200, 50, 50)
    alpha = _rect_alpha()
    out = match_subject_color(frame, bg, alpha, 1.0).astype(int)
    interior = out[32, 64]
    assert int(interior[0]) > 100  # pulled toward bg R=200
    assert int(interior[1]) < 100  # pulled toward bg G=50
    # Shift is capped (documented max +/-40 levels at strength 1).
    assert int(interior[0]) <= 140
    assert int(interior[1]) >= 60
    # Exterior (alpha=0) untouched exactly.
    np.testing.assert_array_equal(out[0:4, 0:4], frame[0:4, 0:4])


def test_color_match_no_subject_is_identity() -> None:
    frame = _uniform(100)
    bg = _uniform(200)
    alpha = np.zeros((H, W), dtype=np.float32)
    np.testing.assert_array_equal(match_subject_color(frame, bg, alpha, 1.0), frame)


def test_color_match_invalid_strength_raises() -> None:
    frame = _uniform(100)
    bg = _uniform(200)
    alpha = np.ones((H, W), dtype=np.float32)
    with pytest.raises(ValueError):
        match_subject_color(frame, bg, alpha, -0.1)
    with pytest.raises(ValueError):
        match_subject_color(frame, bg, alpha, 1.1)


# ---------------------------------------------------------------------------
# Dramatic intensity scaling (apply_look)
# ---------------------------------------------------------------------------


def _key_left_delta(intensity: int) -> float:
    frame = _uniform(120)
    bg = _uniform(180)
    alpha = np.ones((H, W), dtype=np.float32)
    look = LookConfig(
        dramatic_intensity=intensity,
        key_light_strength=0.5,
        fill_light_strength=0.0,
        rim_light_strength=0.0,
        shadow_opacity=0.0,
        spotlight_strength=0.0,
        vignette_strength=0.0,
        subject_color_match=0.0,
        light_direction="left",
    )
    out = apply_look(frame, bg, alpha, look)
    return float(_luma(out)[:, : W // 2].mean() - _luma(frame)[:, : W // 2].mean())


def test_dramatic_intensity_monotonic_in_key_effect() -> None:
    d0 = _key_left_delta(0)
    d35 = _key_left_delta(35)
    d100 = _key_left_delta(100)
    assert d100 >= d35 >= d0
    assert d100 > d0


def test_apply_look_shape_mismatch_raises() -> None:
    frame = _uniform(120)
    bg = _uniform(180, h=32, w=32)
    alpha = np.ones((H, W), dtype=np.float32)
    with pytest.raises(ValueError):
        apply_look(frame, bg, alpha, LookConfig())
    with pytest.raises(ValueError):
        apply_look(frame, _uniform(180), np.ones((8, 8), dtype=np.float32), LookConfig())


def test_apply_look_professional_preserves_subject_interior() -> None:
    # Synthetic "person": grey subject rect with a soft edge, different bg.
    frame = _uniform(120)
    bg = _uniform(190)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[16:-16, 32:-32] = 1.0
    # Soften the alpha edge by one step of 0.5 around the rect.
    alpha[15, 32:-32] = 0.5
    alpha[16:-16, 31] = 0.5
    look = load_preset("professional")
    out = apply_look(frame, bg, alpha, look)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    interior = (slice(28, 36), slice(56, 72))
    mad = float(
        np.abs(out[interior].astype(np.float64) - frame[interior].astype(np.float64)).mean()
    )
    assert mad < 25.0  # modest grading only; the person is not recoloured


# ---------------------------------------------------------------------------
# load_preset()
# ---------------------------------------------------------------------------


def test_load_preset_all_five_validate() -> None:
    for name in ("natural", "professional", "cinematic", "dramatic", "audition"):
        look = load_preset(name)
        assert look.preset == name


def test_load_preset_professional_matches_spec_values() -> None:
    look = load_preset("professional")
    assert look.dramatic_intensity == 35
    assert look.key_light_strength == 0.55
    assert look.fill_light_strength == 0.30
    assert look.rim_light_strength == 0.10
    assert look.shadow_opacity == 0.25
    assert look.shadow_blur == 12
    assert look.spotlight_strength == 0.15
    assert look.vignette_strength == 0.10
    assert look.color_temperature_kelvin == 5600
    assert look.light_direction == "left"
    assert look.background_blur == 0.0
    assert look.subject_color_match == 0.0


def test_load_preset_cinematic_values() -> None:
    look = load_preset("cinematic")
    assert look.dramatic_intensity == 60
    assert look.key_light_strength == 0.65
    assert look.rim_light_strength == 0.20
    assert look.shadow_opacity == 0.35
    assert look.vignette_strength == 0.20


def test_load_preset_unknown_raises() -> None:
    with pytest.raises((FileNotFoundError, ValueError)):
        load_preset("no-such-preset")


def test_load_preset_path_traversal_rejected() -> None:
    with pytest.raises(ValueError):
        load_preset("../professional")


def test_load_preset_custom_dir(tmp_path: Path) -> None:
    import yaml

    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "mine.yaml").write_text(
        yaml.safe_dump({"dramatic_intensity": 42, "key_light_strength": 0.3}),
        encoding="utf-8",
    )
    look = load_preset("mine", presets_dir=presets)
    assert look.preset == "mine"
    assert look.dramatic_intensity == 42
    assert look.key_light_strength == 0.3
