"""Subject statistics derived from an alpha matte."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SubjectStats:
    fraction: float  # fraction of pixels with alpha > 0.5
    bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1); x1/y1 exclusive
    mean_alpha: float  # mean alpha over the whole frame, 0..1


def subject_stats(alpha: np.ndarray) -> SubjectStats:
    """Fraction, bounding box (of ``alpha > 0.5``) and mean of a matte.

    ``bbox`` is ``None`` when no pixel exceeds 0.5 (empty subject). The
    upper bounds are exclusive (Python slice convention), matching the
    size of the covered region: ``bbox`` of a 10x10 block at the origin is
    ``(0, 0, 10, 10)``.
    """
    matte = np.asarray(alpha)
    if matte.ndim != 2:
        raise ValueError(f"alpha must be 2D HxW, got shape {matte.shape}")
    if matte.size == 0:
        return SubjectStats(fraction=0.0, bbox=None, mean_alpha=0.0)
    foreground = matte > 0.5
    fraction = float(foreground.mean())
    mean_alpha = float(np.clip(matte.astype(np.float32), 0.0, 1.0).mean())
    if not bool(foreground.any()):
        return SubjectStats(fraction=fraction, bbox=None, mean_alpha=mean_alpha)
    rows = np.where(foreground.any(axis=1))[0]
    cols = np.where(foreground.any(axis=0))[0]
    bbox = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    return SubjectStats(fraction=fraction, bbox=bbox, mean_alpha=mean_alpha)


__all__ = ["SubjectStats", "subject_stats"]
