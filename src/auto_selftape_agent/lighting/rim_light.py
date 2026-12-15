"""Warm rim light concentrated on the subject's edge band.

Exact math: the rim mask is the refinement soft edge band
(:func:`auto_selftape_agent.refinement.edges.soft_edge_band`, width 4 px)
intersected with the subject side of the matte (``alpha >= 0.5``), so only
pixels just *inside* the subject edge receive light -- deep interior and
exterior pixels are returned exactly unchanged. Inside the mask we add a
warm tint scaled by the directional factor and ``rim_light_strength``::

    out = frame + mask * dir_factor * rim_strength * (80, 42, 14)

clipped/rounded to uint8. ``dir_factor = 0.65 + 0.35 * u`` with ``u`` the
same directional coordinate as the key light (see
:mod:`auto_selftape_agent.lighting.key_fill`): the light-facing side gets the
full addition, the opposite side 30% of it. Frontal light uses the constant
factor 0.65. ``rim_light_strength == 0`` is an exact identity.
"""

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_alpha, validate_rgb
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.refinement.edges import soft_edge_band

RIM_TINT = np.array([80.0, 42.0, 14.0])
_EDGE_WIDTH_PX = 4


def _directional_factor(height: int, width: int, direction: str) -> np.ndarray:
    xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    if direction == "left":
        u = np.broadcast_to(1.0 - 2.0 * xs, (height, width))
    elif direction == "right":
        u = np.broadcast_to(2.0 * xs - 1.0, (height, width))
    elif direction == "high":
        u = np.broadcast_to(1.0 - 2.0 * ys, (height, width))
    elif direction == "frontal":
        return np.full((height, width), 0.65)
    else:
        raise ValueError(f"unknown light_direction {direction!r}")
    return 0.65 + 0.35 * u


def apply_rim_light(frame_rgb: np.ndarray, alpha: np.ndarray, look: LookConfig) -> np.ndarray:
    """Add warm rim light on the subject edge band (see module docstring).

    ``rim_light_strength == 0`` -> exact copy.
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
    weight = np.where(band, factor * strength, 0.0)[:, :, None]
    graded = frame.astype(np.float64) + weight * RIM_TINT[None, None, :]
    return clip_round(graded)


__all__ = ["apply_rim_light"]
