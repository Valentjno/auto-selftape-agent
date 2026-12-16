"""Key/fill lighting and colour-temperature gains.

Key light (exact math)
----------------------
A normalised directional coordinate ``u`` in ``[-1, 1]`` is built from the
pixel position and ``look.light_direction``:

- ``left``:    ``u = 1 - 2x``        (brightest at the left edge)
- ``right``:   ``u = 2x - 1``        (brightest at the right edge)
- ``high``:    ``u = 1 - 2y``        (brightest at the top edge)
- ``frontal``: ``u = 1 - 2r`` where ``r = sqrt((2x-1)^2 + (2y-1)^2) / sqrt(2)``
  in ``[0, 1]``, so ``u`` spans ``[-1, 1]`` (brightest at the frame centre,
  darkest at the corners)

The multiplicative key field is ``1 + 0.35 * key_strength * u`` -- so at full
strength the luminance change is bounded to +/-35% (plus rounding). The field
is blended in weighted by alpha::

    graded = frame * (1 + alpha * 0.35 * key_strength * u)

Fill light (exact math)
-----------------------
A uniform additive lift of ``fill_strength * 0.12 * 255`` levels (max
+30.6 levels at strength 1), also weighted by alpha::

    graded += alpha * fill_strength * 0.12 * 255

When both strengths are 0 the input is returned as an exact copy.

Colour temperature
------------------
:func:`kelvin_to_gains` is a documented linear approximation around the
5600 K neutral point: with ``t = (5600 - kelvin) / 1000`` (positive when the
target is *warmer* than neutral), gains are
``R = 1 + 0.05t``, ``G = 1 + 0.01t``, ``B = 1 - 0.08t``, each clamped to
``[0.5, 1.5]``. At exactly 5600 K, ``t == 0`` and the gains are exactly
``(1.0, 1.0, 1.0)`` -- the identity property the tests rely on. Warmer targets
raise R and lower B; cooler targets do the opposite.
"""

import math
from functools import lru_cache

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_alpha, validate_rgb
from auto_selftape_agent.lighting.config import LookConfig

KEY_AMPLITUDE = 0.35
FILL_LIFT_FRACTION = 0.12


def kelvin_to_gains(kelvin: float) -> tuple[float, float, float]:
    """Per-channel (R, G, B) gains for a colour temperature (see module doc).

    ``5600 -> (1.0, 1.0, 1.0)`` exactly. Raises ``ValueError`` for
    non-positive temperatures.
    """
    kelvin = float(kelvin)
    if not math.isfinite(kelvin) or kelvin <= 0:
        raise ValueError(f"kelvin must be positive, got {kelvin}")
    if kelvin == 5600.0:
        return (1.0, 1.0, 1.0)
    t = (5600.0 - kelvin) / 1000.0
    gains = (1.0 + 0.05 * t, 1.0 + 0.01 * t, 1.0 - 0.08 * t)
    return tuple(float(min(1.5, max(0.5, g))) for g in gains)  # type: ignore[return-value]


@lru_cache(maxsize=32)
def _directional_field(height: int, width: int, direction: str) -> np.ndarray:
    """Directional coordinate ``u`` in [-1, 1] (frontal: [-1, 1] via 1-2r).

    Cached per (height, width, direction): the field depends only on frame
    geometry, and callers must treat the returned array as read-only (it is
    only ever read into new temporaries).
    """
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    if direction == "left":
        return np.broadcast_to(1.0 - 2.0 * xs, (height, width)).copy()
    if direction == "right":
        return np.broadcast_to(2.0 * xs - 1.0, (height, width)).copy()
    if direction == "high":
        return np.broadcast_to(1.0 - 2.0 * ys, (height, width)).copy()
    if direction == "frontal":
        r = np.sqrt((2.0 * xs - 1.0) ** 2 + (2.0 * ys - 1.0) ** 2) / math.sqrt(2.0)
        return (1.0 - 2.0 * r).astype(np.float32, copy=False)
    raise ValueError(f"unknown light_direction {direction!r}")


def apply_key_fill(frame_rgb: np.ndarray, alpha: np.ndarray, look: LookConfig) -> np.ndarray:
    """Apply key (directional multiply) + fill (uniform lift) weighted by alpha.

    Both strengths 0 -> exact copy of ``frame_rgb``. See the module docstring
    for the exact field/lift formulas and the +/-35% amplitude bound.
    """
    frame = validate_rgb("frame_rgb", frame_rgb)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    matte = validate_alpha(alpha, height, width)
    key = float(look.key_light_strength)
    fill = float(look.fill_light_strength)
    if key == 0.0 and fill == 0.0:
        return np.array(frame, copy=True)

    graded = frame.astype(np.float32)
    if key != 0.0:
        u = _directional_field(height, width, str(look.light_direction))
        factor = 1.0 + matte * (KEY_AMPLITUDE * key * u)
        graded = graded * factor[:, :, None]
    if fill != 0.0:
        lift = FILL_LIFT_FRACTION * 255.0 * fill
        graded = graded + matte[:, :, None] * lift
    return clip_round(graded)


def apply_kelvin_gains(image_rgb: np.ndarray, kelvin: float) -> np.ndarray:
    """Multiply an image by :func:`kelvin_to_gains`; 5600 K is exact identity."""
    arr = validate_rgb("image_rgb", image_rgb)
    gains = kelvin_to_gains(kelvin)
    if gains == (1.0, 1.0, 1.0):
        return np.array(arr, copy=True)
    return clip_round(arr.astype(np.float32) * np.array(gains, dtype=np.float32)[None, None, :])


__all__ = ["apply_key_fill", "apply_kelvin_gains", "kelvin_to_gains"]
