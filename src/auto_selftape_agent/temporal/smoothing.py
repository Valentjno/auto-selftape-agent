"""Causal exponential-smoothing step for alpha mattes.

The public streaming API is :mod:`auto_selftape_agent.temporal.stabilization`;
this module holds only the one-step recurrence so it can be unit-checked and
reused (a future flow-warped variant would warp ``previous`` before calling
the same step) without duplicating the formula.
"""

import numpy as np


def _ema_step(previous: np.ndarray, raw: np.ndarray, strength: float) -> np.ndarray:
    """One causal EMA step: ``(1-strength)*raw + strength*previous``.

    Both inputs are float32 HxW mattes of identical shape (validated by the
    caller). Returns a new float32 array clipped to ``[0, 1]``; neither input
    is mutated.
    """
    blended = (1.0 - strength) * raw + strength * previous
    return np.clip(blended, 0.0, 1.0).astype(np.float32, copy=False)


__all__ = ["_ema_step"]
