"""Aggregate QC metrics over per-frame values collected during a run."""

from collections.abc import Iterable, Sequence

import numpy as np

from auto_selftape_agent.temporal.stabilization import mask_variation


def fractions_to_empty_ratio(fractions: Sequence[float], eps: float = 0.001) -> float:
    """Ratio of frames whose subject fraction is ``< eps`` (0.0 for no frames)."""
    if not fractions:
        return 0.0
    empty = sum(1 for f in fractions if float(f) < float(eps))
    return empty / len(fractions)


def mean_mask_variation(alphas: Iterable[np.ndarray]) -> float:
    """Mean |delta alpha| over consecutive pairs (reuses temporal metric)."""
    return float(mask_variation(alphas))
