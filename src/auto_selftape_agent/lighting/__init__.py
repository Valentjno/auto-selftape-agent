"""Procedural lighting package: LookConfig + the apply_look orchestration.

``apply_look`` order (pinned):

    effective look (dramatic scaling)
      -> shadow on background
      -> spotlight on background
      -> vignette on background
      -> background blur
      -> edge spill repair toward the chosen background
      -> composite subject over background
      -> subject colour match
      -> key/fill over subject
      -> colour-temperature (kelvin) gains, subject-weighted
      -> rim light on subject edge band

Dramatic scaling (single documented formula): with
``f = 0.5 + dramatic_intensity / 100`` (0.5 at intensity 0, 1.0 at 50, 1.5 at
100), the key, shadow-opacity, spotlight and vignette strengths are scaled
by ``f`` and clamped to [0, 1]. Fill, rim, background blur, subject colour
match, kelvin and light direction are *not* scaled. Because ``f`` is
monotonically increasing in intensity, the key-light luminance delta is
monotonic in ``dramatic_intensity`` for fixed other parameters (intensity
100 >= 35 >= 0, with clamping only flattening the top). Preset YAML values
remain the base values this scaling applies to.

Kelvin gains are blended through the matte (``alpha`` weight) so pure
background pixels keep their exact graded background values; at 5600 K the
gains are exactly (1, 1, 1) and the step is skipped entirely.

Identity property: with every strength at 0 (and kelvin at 5600 K),
``apply_look`` is exactly :func:`compositing.blend.composite`.
"""

import numpy as np

from auto_selftape_agent.compositing.background import blur_background
from auto_selftape_agent.compositing.blend import (
    clip_round,
    composite,
    validate_alpha,
    validate_rgb,
)
from auto_selftape_agent.compositing.color_match import match_subject_color
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.lighting.key_fill import (
    apply_kelvin_gains,
    apply_key_fill,
    kelvin_to_gains,
)
from auto_selftape_agent.lighting.rim_light import apply_rim_light
from auto_selftape_agent.lighting.shadows import apply_shadow
from auto_selftape_agent.lighting.vignette import apply_spotlight, apply_vignette
from auto_selftape_agent.refinement.edges import soft_edge_band

_SCALED_FIELDS = (
    "key_light_strength",
    "shadow_opacity",
    "spotlight_strength",
    "vignette_strength",
)


def _effective_look(look: LookConfig) -> LookConfig:
    """Return ``look`` with dramatic-scaled strengths (see module docstring)."""
    factor = 0.5 + float(look.dramatic_intensity) / 100.0
    updates = {
        field: min(1.0, max(0.0, float(getattr(look, field)) * factor)) for field in _SCALED_FIELDS
    }
    return look.model_copy(update=updates)


def apply_look(
    frame_rgb: np.ndarray,
    background_rgb: np.ndarray,
    alpha: np.ndarray,
    look: LookConfig,
) -> np.ndarray:
    """Grade one frame: shadow/spotlight/vignette/blur on bg, composite, grade subject.

    ``frame_rgb``/``background_rgb``: uint8 HxWx3 (same HxW); ``alpha`` float
    HxW in [0, 1]. Shape mismatches raise ``ValueError``. Returns uint8
    HxWx3. See the module docstring for the exact order and dramatic scaling.
    """
    frame = validate_rgb("frame_rgb", frame_rgb)
    background = validate_rgb("background_rgb", background_rgb)
    if frame.shape != background.shape:
        raise ValueError(
            f"frame_rgb and background_rgb must share HxWx3 shape, got "
            f"{frame.shape} vs {background.shape}"
        )
    height, width = int(frame.shape[0]), int(frame.shape[1])
    matte = validate_alpha(alpha, height, width)

    effective = _effective_look(look)

    # Zero-strength stages are skipped entirely (their sub-functions would
    # return an exact copy anyway, so this is a pure fast path).
    graded_bg = background
    if float(effective.shadow_opacity) > 0.0:
        graded_bg = apply_shadow(graded_bg, matte, effective)
    if float(effective.spotlight_strength) > 0.0:
        graded_bg = apply_spotlight(graded_bg, effective)
    if float(effective.vignette_strength) > 0.0:
        graded_bg = apply_vignette(graded_bg, effective)
    if float(effective.background_blur) > 0.0:
        graded_bg = blur_background(graded_bg, float(effective.background_blur))

    # Edge spill repair: semi-transparent matte-edge pixels captured from the
    # original (often bright) room would otherwise show as a reflective
    # fringe against a dark chosen background. Blend those pixels toward the
    # graded background colour itself, so the border follows whichever
    # background was selected. Interior (alpha=1) and exterior (alpha=0)
    # pixels are untouched.
    fg_frame = frame
    edge_blend = float(effective.edge_background_blend)
    if edge_blend > 0.0:
        band = soft_edge_band(matte, width_px=4).astype(np.float32)
        weight = (band * (1.0 - matte) * edge_blend)[:, :, None]
        if bool((weight > 0).any()):
            fg_frame = (
                frame.astype(np.float32) * (1.0 - weight) + graded_bg.astype(np.float32) * weight
            )

    result = composite(fg_frame, graded_bg, matte)
    if float(effective.subject_color_match) > 0.0:
        result = match_subject_color(result, graded_bg, matte, float(effective.subject_color_match))
    if float(effective.key_light_strength) > 0.0 or float(effective.fill_light_strength) > 0.0:
        result = apply_key_fill(result, matte, effective)
    if float(effective.color_temperature_kelvin) != 5600.0:
        kelvin_graded = apply_kelvin_gains(result, float(effective.color_temperature_kelvin))
        weight = matte[:, :, None]
        result = clip_round(
            result.astype(np.float32) * (1.0 - weight) + kelvin_graded.astype(np.float32) * weight
        )
    if float(effective.rim_light_strength) > 0.0:
        result = apply_rim_light(result, matte, effective, background_rgb=graded_bg)
    return result


__all__ = ["LookConfig", "apply_look", "kelvin_to_gains"]
