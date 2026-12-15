"""Cast shadow rendered on the background behind the subject.

Exact math:

- The alpha matte is shifted *opposite* the light direction by
  ``offset_px = round(4 + 12 * shadow_opacity)`` px (4..16 px): light from
  the left casts the shadow to the right (``+x``), from the right to ``-x``,
  from above (``high``) downward (``+y``), and frontal light casts a small
  downward shadow (``+y``).
- The shifted matte is Gaussian-blurred with ``sigma = shadow_blur / 2``
  (``shadow_blur == 0`` means no blur) when ``shadow_blur > 0``.
- Darkening is masked to the background only:
  ``map = blurred_shifted_alpha * (1 - alpha)`` so pixels underneath the
  subject are never double-darkened.
- Output: ``bg * (1 - shadow_opacity * map[..., None])``, rounded/clipped.

``shadow_opacity == 0`` returns an exact copy of the background.
"""

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_alpha, validate_rgb
from auto_selftape_agent.lighting.config import LookConfig

# (dy, dx) shadow displacement direction per light direction.
_OFFSET_SIGNS: dict[str, tuple[int, int]] = {
    "left": (0, 1),
    "right": (0, -1),
    "high": (1, 0),
    "frontal": (1, 0),
}


def _shift_alpha(alpha: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a matte by (dy, dx) with zero fill (never wraps)."""
    height, width = alpha.shape
    out = np.zeros_like(alpha)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return out
    out[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = alpha[src_y0:src_y1, src_x0:src_x1]
    return out


def apply_shadow(background_rgb: np.ndarray, alpha: np.ndarray, look: LookConfig) -> np.ndarray:
    """Darken the background with an offset, blurred copy of the matte.

    ``shadow_opacity == 0`` -> exact copy of ``background_rgb``.
    """
    background = validate_rgb("background_rgb", background_rgb)
    height, width = int(background.shape[0]), int(background.shape[1])
    matte = validate_alpha(alpha, height, width)
    opacity = float(look.shadow_opacity)
    if opacity == 0.0:
        return np.array(background, copy=True)

    direction = str(look.light_direction)
    if direction not in _OFFSET_SIGNS:
        raise ValueError(f"unknown light_direction {direction!r}")
    sign_y, sign_x = _OFFSET_SIGNS[direction]
    offset = int(round(4 + 12 * opacity))
    shifted = _shift_alpha(matte, sign_y * offset, sign_x * offset)

    blur_px = int(look.shadow_blur)
    if blur_px > 0:
        try:
            import cv2

            shifted = cv2.GaussianBlur(shifted, (0, 0), sigmaX=blur_px / 2.0)
        except ImportError:  # pragma: no cover - cv2 is a base dependency
            from PIL import Image, ImageFilter

            shifted = (
                np.asarray(
                    Image.fromarray((shifted * 255).astype(np.uint8)).filter(
                        ImageFilter.GaussianBlur(blur_px / 2.0)
                    ),
                    dtype=np.float32,
                )
                / 255.0
            )

    shadow_map = shifted.astype(np.float64) * (1.0 - matte.astype(np.float64))
    graded = background.astype(np.float64) * (1.0 - opacity * shadow_map[:, :, None])
    return clip_round(graded)


__all__ = ["apply_shadow"]
