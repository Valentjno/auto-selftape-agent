"""Scene statistics for a single RGB frame.

Deliberately small and deterministic: mean luma (BT.601, 0..255 range),
Laplacian variance as a sharpness proxy (high = textured/sharp, ~0 = flat),
and Canny edge density (fraction of edge pixels). These feed diagnostics
and later router/QC decisions; they are measurements, not judgements.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneInfo:
    width: int
    height: int
    mean_luminance: float  # BT.601 luma mean, 0..255
    laplacian_variance: float  # sharpness proxy; ~0 for a flat frame
    edge_density: float  # fraction of Canny edge pixels, 0..1


def _validate_frame(frame_rgb: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame_rgb must be HxWx3, got shape {frame.shape}")
    if frame.size == 0:
        raise ValueError("frame_rgb must be non-empty")
    return frame


def luma(frame_rgb: np.ndarray) -> np.ndarray:
    """BT.601 luma (float32, same scale as the input values)."""
    frame = _validate_frame(frame_rgb).astype(np.float32)
    return frame @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def analyze_frame(frame_rgb: np.ndarray) -> SceneInfo:
    """Measure ``SceneInfo`` for one uint8 RGB frame."""
    import cv2

    frame = _validate_frame(frame_rgb)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    gray = luma(frame)
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    laplacian_variance = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    edges = cv2.Canny(gray_u8, 50, 150)
    edge_density = float((edges > 0).mean()) if edges.size else 0.0
    return SceneInfo(
        width=width,
        height=height,
        mean_luminance=float(gray.mean()),
        laplacian_variance=laplacian_variance,
        edge_density=edge_density,
    )


__all__ = ["SceneInfo", "analyze_frame", "luma"]
