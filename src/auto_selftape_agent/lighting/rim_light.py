"""Warm rim light concentrated on the subject's edge band.

Exact math: the rim mask is the refinement soft edge band
(:func:`auto_selftape_agent.refinement.edges.soft_edge_band`, width 4 px)
intersected with the subject side of the matte (``alpha >= 0.5``), so only
pixels just *inside* the subject edge receive light -- deep interior and
exterior pixels are returned exactly unchanged. The mask is feathered in
two levels to avoid a hard outline step at high strength: the eroded core
of the band takes full weight (``taper = 1.0``) and the outer ring of the
band takes half weight (``taper = 0.5``). Inside the mask we add a warm
tint scaled by the taper, the directional factor and
``rim_light_strength``::

    out = frame + mask * taper * dir_factor * rim_strength * (80, 42, 14)

clipped/rounded to uint8. ``dir_factor = 0.65 + 0.35 * u`` with ``u`` the
same directional coordinate as the key light (see
:mod:`auto_selftape_agent.lighting.key_fill`): the light-facing side gets the
full addition, the opposite side 30% of it. Frontal light uses the constant
factor 0.65. ``rim_light_strength == 0`` is an exact identity.

When ``background_rgb`` is given (``apply_look`` always passes the graded
background), the tint is blended 55% warm tint / 45% background ambient colour
(mean where ``alpha < 0.1``): the rim automatically follows the chosen
background instead of reading as a bright reflective outline on dark
backdrops.
"""

from functools import lru_cache

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_alpha, validate_rgb
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.refinement.edges import soft_edge_band

RIM_TINT = np.array([80.0, 42.0, 14.0], dtype=np.float32)
_EDGE_WIDTH_PX = 4
_RING_TAPER = 0.5


@lru_cache(maxsize=32)
def _directional_factor(height: int, width: int, direction: str) -> np.ndarray:
    """Directional rim factor in [0.3, 1.0] (cached per geometry; read-only)."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    if direction == "left":
        u = np.broadcast_to(1.0 - 2.0 * xs, (height, width))
    elif direction == "right":
        u = np.broadcast_to(2.0 * xs - 1.0, (height, width))
    elif direction == "high":
        u = np.broadcast_to(1.0 - 2.0 * ys, (height, width))
    elif direction == "frontal":
        return np.full((height, width), 0.65, dtype=np.float32)
    else:
        raise ValueError(f"unknown light_direction {direction!r}")
    return (0.65 + 0.35 * u).astype(np.float32, copy=False)


def apply_rim_light(
    frame_rgb: np.ndarray,
    alpha: np.ndarray,
    look: LookConfig,
    background_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Add warm rim light on the subject edge band (see module docstring).

    ``rim_light_strength == 0`` -> exact copy. With ``background_rgb``, the
    tint adapts toward the background ambient colour (see module docstring).
    """
    frame = validate_rgb("frame_rgb", frame_rgb)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    matte = validate_alpha(alpha, height, width)
    strength = float(look.rim_light_strength)
    if strength == 0.0:
        return np.array(frame, copy=True)

    band = soft_edge_band(matte, width_px=_EDGE_WIDTH_PX) & (matte >= 0.5)
    if not bool(band.any()):
        return np.array(frame, copy=True)
    factor = _directional_factor(height, width, str(look.light_direction))
    # Two-level feather: eroded band core at full weight, outer ring at half.
    try:
        import cv2

        core = cv2.erode(band.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool) & band
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        core = band
    taper = np.where(core, 1.0, _RING_TAPER).astype(np.float32)
    weight = np.where(band, factor * (strength * taper), 0.0).astype(np.float32)[:, :, None]
    tint = RIM_TINT
    if background_rgb is not None:
        background = validate_rgb("background_rgb", background_rgb)
        if background.shape != frame.shape:
            raise ValueError(
                f"background_rgb must match frame_rgb shape, got "
                f"{background.shape} vs {frame.shape}"
            )
        ambient_mask = matte < 0.1
        if bool(ambient_mask.any()):
            ambient = background[ambient_mask].mean(axis=0, dtype=np.float64)
        else:
            ambient = background.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        tint = (0.55 * RIM_TINT + 0.45 * ambient).astype(np.float32)
    graded = frame.astype(np.float32) + weight * tint[None, None, :]
    return clip_round(graded)


__all__ = ["apply_rim_light"]
