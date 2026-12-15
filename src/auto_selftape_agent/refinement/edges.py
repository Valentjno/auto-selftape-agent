"""Edge-band geometry for alpha refinement.

The soft edge band is where refinement is allowed to change alpha: every
pixel whose alpha is genuinely soft (``0.05 < alpha < 0.95``), dilated by
``width_px``, plus a ``width_px``-wide ring around the hard foreground
boundary (``alpha > 0.5`` dilated minus eroded) so that even a razor-sharp
0/1 step has a band to soften into. Deep interior (alpha ~ 1, far from the
boundary) and far exterior (alpha ~ 0) are outside the band and must be
preserved exactly by consumers such as :func:`refine_alpha`.
"""

import numpy as np


def _dilate(mask: np.ndarray, width_px: int) -> np.ndarray:
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        cv2 = None
    binary = mask.astype(np.uint8)
    size = 2 * width_px + 1
    kernel = np.ones((size, size), dtype=np.uint8)
    if cv2 is not None:
        return cv2.dilate(binary, kernel).astype(bool)
    # Numpy fallback (only reached if opencv is unavailable): separable shifts.
    out = binary.copy()
    for _ in range(width_px):
        shifted = out.copy()
        shifted[1:, :] = np.maximum(shifted[1:, :], out[:-1, :])
        shifted[:-1, :] = np.maximum(shifted[:-1, :], out[1:, :])
        out = shifted
        shifted = out.copy()
        shifted[:, 1:] = np.maximum(shifted[:, 1:], out[:, :-1])
        shifted[:, :-1] = np.maximum(shifted[:, :-1], out[:, 1:])
        out = shifted
    return out.astype(bool)


def _erode(mask: np.ndarray, width_px: int) -> np.ndarray:
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        cv2 = None
    binary = mask.astype(np.uint8)
    size = 2 * width_px + 1
    kernel = np.ones((size, size), dtype=np.uint8)
    if cv2 is not None:
        return cv2.erode(binary, kernel).astype(bool)
    return ~_dilate(~mask, width_px)


def soft_edge_band(alpha: np.ndarray, width_px: int = 3) -> np.ndarray:
    """Boolean ``HxW`` mask of pixels refinement may touch (see module doc)."""
    matte = np.asarray(alpha)
    if matte.ndim != 2:
        raise ValueError(f"alpha must be 2D HxW, got shape {matte.shape}")
    if width_px < 0:
        raise ValueError(f"width_px must be >= 0, got {width_px}")
    soft = (matte > 0.05) & (matte < 0.95)
    if width_px == 0:
        return soft
    foreground = matte > 0.5
    boundary_ring = _dilate(foreground, width_px) & ~_erode(foreground, width_px)
    return _dilate(soft, width_px) | boundary_ring


__all__ = ["soft_edge_band"]
