"""Segmentation helpers built on alpha mattes.

Foreground convention (shared with the analyzer): a pixel is foreground
iff ``alpha > threshold`` (strict), default threshold 0.5. ``person_mask``
materialises that as a uint8 ``{0, 255}`` mask; ``mask_fraction`` is its
mean -- the "person presence" fraction used for empty-mask guards.
"""

import numpy as np


def _validate_alpha(alpha: np.ndarray) -> np.ndarray:
    matte = np.asarray(alpha)
    if matte.ndim != 2:
        raise ValueError(f"alpha must be 2D HxW, got shape {matte.shape}")
    return matte


def person_mask(alpha: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binarise an alpha matte to a uint8 mask with values in ``{0, 255}``."""
    matte = _validate_alpha(alpha)
    return ((matte > threshold) * 255).astype(np.uint8)


def mask_fraction(alpha: np.ndarray) -> float:
    """Fraction of foreground pixels (``alpha > 0.5``) in an alpha matte."""
    matte = _validate_alpha(alpha)
    if matte.size == 0:
        return 0.0
    return float((matte > 0.5).mean())


__all__ = ["mask_fraction", "person_mask"]
