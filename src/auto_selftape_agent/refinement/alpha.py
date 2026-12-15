"""Alpha refinement: edge-band-only smoothing of a matte.

``refine_alpha`` tidies the matte's transition band without ever touching
convincing foreground/background: pixels outside the soft edge band (see
:mod:`auto_selftape_agent.refinement.edges`) are copied through exactly, so
deep interior stays exactly 1 and far exterior stays exactly 0. Inside the
band, alpha is blended toward a Gaussian-smoothed copy.

Why Gaussian-with-an-edge-mask rather than a joint bilateral filter: the
project pins ``opencv-python-headless``, which does **not** ship
``cv2.ximgproc`` (verified locally: ``hasattr(cv2, "ximgproc")`` is False),
so there is no guided/joint bilateral filter available. The mask-limited
Gaussian above is the documented fallback and behaves well here: it softens
razor-sharp steps *and* speckled soft edges, but only within a few pixels
of the boundary. When the source frame is supplied, blending is reduced
where the frame's luma gradient is strong (edge-stopping), so smoothing
does not pull the matte off a real image edge.

This is a *disable-able* tidy-up only (``settings.models.refinement``):
it never recolours subject pixels and never invents detail -- it only
re-distributes alpha values already near the matte boundary.
"""

import numpy as np

from auto_selftape_agent.refinement.edges import soft_edge_band


def _gaussian_blur(values: np.ndarray, sigma: float) -> np.ndarray:
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        cv2 = None
    if cv2 is not None:
        return cv2.GaussianBlur(values, (0, 0), sigmaX=sigma)
    # Separable numpy fallback with a small fixed kernel.
    radius = max(1, int(round(3 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs**2) / (2 * sigma**2)).astype(np.float32)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, padded)
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, horizontal)[
        radius:-radius, radius:-radius
    ]


def refine_alpha(
    alpha: np.ndarray,
    frame_rgb: np.ndarray | None = None,
    *,
    width_px: int = 3,
    sigma: float = 1.0,
) -> np.ndarray:
    """Return a refined float32 alpha in ``[0, 1]`` (same shape as ``alpha``).

    Only pixels inside :func:`soft_edge_band` may change; everything else is
    preserved exactly. ``frame_rgb`` (optional uint8 HxWx3, same HxW as the
    matte) enables luma-edge-stopped blending. Constant mattes (all 0 or
    all 1) have an empty band and are returned unchanged.
    """
    matte = np.asarray(alpha, dtype=np.float32)
    if matte.ndim != 2:
        raise ValueError(f"alpha must be 2D HxW, got shape {matte.shape}")
    if frame_rgb is not None:
        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[:2] != matte.shape:
            raise ValueError(
                f"frame_rgb must be HxWx3 matching alpha {matte.shape}, got shape {frame.shape}"
            )
    original = np.clip(matte, 0.0, 1.0).astype(np.float32, copy=False)
    if original.size == 0:
        return original.copy()

    band = soft_edge_band(original, width_px=width_px)
    if not bool(band.any()):
        return original.copy()

    blurred = _gaussian_blur(original, sigma)
    strength = band.astype(np.float32)
    if frame_rgb is not None:
        luma = np.asarray(frame_rgb, dtype=np.float32) @ np.array(
            [0.299, 0.587, 0.114], dtype=np.float32
        )
        luma /= 255.0
        grad_y, grad_x = np.gradient(luma)
        grad = np.sqrt(grad_x**2 + grad_y**2)
        # Mild edge stop: a strong frame edge (grad ~ 1) keeps ~20% smoothing,
        # a flat region (grad ~ 0) keeps full smoothing.
        strength = strength / (1.0 + 4.0 * grad)

    blended = original * (1.0 - strength) + blurred * strength
    refined = np.where(band, blended, original)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


__all__ = ["refine_alpha"]
