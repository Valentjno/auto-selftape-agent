"""Background statistics: what the non-subject part of the frame looks like."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BackgroundStats:
    mean_color: tuple[float, float, float] | None  # RGB mean where alpha < 0.1
    fraction: float  # fraction of pixels with alpha < 0.1

    @property
    def background_mean_color(self) -> tuple[float, float, float] | None:
        """Alias for ``mean_color`` (readability at call sites)."""
        return self.mean_color


def background_stats(frame_rgb: np.ndarray, alpha: np.ndarray) -> BackgroundStats:
    """Mean RGB colour and coverage of background pixels (``alpha < 0.1``).

    Pixels in the soft band (0.1..0.9) are excluded from the colour mean so
    hair/edge spill does not contaminate it. ``mean_color`` is ``None`` when
    the frame has no confident background pixel at all.
    """
    frame = np.asarray(frame_rgb)
    matte = np.asarray(alpha)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame_rgb must be HxWx3, got shape {frame.shape}")
    if matte.shape != frame.shape[:2]:
        raise ValueError(f"alpha shape {matte.shape} does not match frame shape {frame.shape[:2]}")
    background = matte < 0.1
    fraction = float(background.mean()) if background.size else 0.0
    if not bool(background.any()):
        return BackgroundStats(mean_color=None, fraction=fraction)
    red, green, blue = (float(v) for v in frame[background].mean(axis=0))
    return BackgroundStats(mean_color=(red, green, blue), fraction=fraction)


__all__ = ["BackgroundStats", "background_stats"]
