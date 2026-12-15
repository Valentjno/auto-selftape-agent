"""Mask sanity checks: subject fraction and empty-mask detection."""

import numpy as np


def subject_fraction(alpha: np.ndarray) -> float:
    """Fraction of pixels with ``alpha > 0.5`` (the solid subject area)."""
    arr = np.asarray(alpha)
    if arr.size == 0:
        return 0.0
    return float(np.count_nonzero(arr > 0.5)) / float(arr.size)


def is_empty_mask(alpha: np.ndarray, eps: float = 0.001) -> bool:
    """True when the subject fraction is below ``eps`` (essentially no subject)."""
    return subject_fraction(alpha) < float(eps)
