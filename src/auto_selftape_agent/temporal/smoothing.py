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


# Motion ramp for the adaptive step: |raw - previous| at or below _ADAPTIVE_LO
# is treated as flicker/noise (full smoothing); at or above _ADAPTIVE_HI the
# pixel genuinely changed coverage this frame (edge crossed it), so the raw
# value is trusted outright. Between the two, per-pixel strength ramps down.
_ADAPTIVE_LO = 0.5
_ADAPTIVE_HI = 1.0


def _adaptive_ema_step(previous: np.ndarray, raw: np.ndarray, strength: float) -> np.ndarray:
    """Motion-adaptive EMA step (per-pixel strength).

    Plain EMA at high strength lags ~2 frames behind fast-moving edges,
    leaving a shadow/fringe on the subject (measured on the real demo clip:
    mean |stable - raw| error of 0.44 at motion pixels for strength 0.7).
    Here the effective strength collapses toward 0 exactly where coverage
    changed sharply this frame, so moving edges track the raw matte while
    static areas keep full flicker smoothing. ``strength == 1.0`` keeps the
    pinned plain-EMA boundary semantics (constant first frame).
    """
    if strength >= 1.0:
        return _ema_step(previous, raw, strength)
    delta = np.abs(raw - previous)
    motion = np.clip((delta - _ADAPTIVE_LO) / (_ADAPTIVE_HI - _ADAPTIVE_LO), 0.0, 1.0)
    effective = (strength * (1.0 - motion)).astype(np.float32, copy=False)
    blended = (1.0 - effective) * raw + effective * previous
    return np.clip(blended, 0.0, 1.0).astype(np.float32, copy=False)


__all__ = ["_adaptive_ema_step", "_ema_step"]
