"""Background vignette and centre spotlight.

Both operate on a full-frame image (in ``apply_look`` they run on the
background *before* compositing, so the subject is never graded by them)
and use the normalised radial coordinate
``r = sqrt((2x-1)^2 + (2y-1)^2) / sqrt(2)`` in ``[0, 1]`` (0 centre, 1 corners).

Vignette (exact): ``factor = 1 - 0.5 * vignette_strength * r^2`` -- corners
darken by up to 50% at strength 1, the centre pixel is untouched.
Spotlight (exact): ``factor = 1 + 0.35 * spotlight_strength * exp(-r^2 / (2*0.42^2))``
-- the centre brightens by up to 35% at strength 1 with a soft Gaussian
falloff. Strength 0 is an exact identity for both.
"""

import math
from functools import lru_cache

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_rgb
from auto_selftape_agent.lighting.config import LookConfig

_VIGNETTE_MAX_DARKEN = 0.5
_SPOTLIGHT_MAX_BRIGHTEN = 0.35
_SPOTLIGHT_SIGMA = 0.42


@lru_cache(maxsize=32)
def _radial(height: int, width: int) -> np.ndarray:
    """Normalised radial coordinate (cached per frame size; read-only)."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    r = np.sqrt((2.0 * xs - 1.0) ** 2 + (2.0 * ys - 1.0) ** 2) / math.sqrt(2.0)
    return r.astype(np.float32, copy=False)


def apply_vignette(image_rgb: np.ndarray, look: LookConfig) -> np.ndarray:
    """Darken toward the corners by ``look.vignette_strength`` (see docstring)."""
    image = validate_rgb("image_rgb", image_rgb)
    strength = float(look.vignette_strength)
    if strength == 0.0:
        return np.array(image, copy=True)
    r = _radial(int(image.shape[0]), int(image.shape[1]))
    factor = 1.0 - _VIGNETTE_MAX_DARKEN * strength * (r * r)
    return clip_round(image.astype(np.float32) * factor[:, :, None])


def apply_spotlight(image_rgb: np.ndarray, look: LookConfig) -> np.ndarray:
    """Brighten the centre radially by ``look.spotlight_strength`` (see docstring)."""
    image = validate_rgb("image_rgb", image_rgb)
    strength = float(look.spotlight_strength)
    if strength == 0.0:
        return np.array(image, copy=True)
    r = _radial(int(image.shape[0]), int(image.shape[1]))
    glow = np.exp(-(r * r) / (2.0 * _SPOTLIGHT_SIGMA**2))
    factor = 1.0 + _SPOTLIGHT_MAX_BRIGHTEN * strength * glow
    return clip_round(image.astype(np.float32) * factor[:, :, None])


__all__ = ["apply_spotlight", "apply_vignette"]
