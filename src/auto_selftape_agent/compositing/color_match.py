"""Subject colour matching toward the background ambient colour.

Exact formula (per channel ``c``):

    ambient_c  = mean of background pixels where alpha < 0.1
                 (fallback: mean of the whole background if no such pixel)
    subject_c  = mean of subject pixels where alpha > 0.9
                 (fallback: alpha > 0.5; if still none, no subject -> identity copy)
    delta_c    = clip(ambient_c - subject_c, -40, +40) * strength
    out        = clip(round(frame + alpha[..., None] * delta), 0, 255)

So the shift is capped at +/-40 levels (at strength 1) to avoid damaging the
person's colours, interior pixels (alpha ~ 1) take the full shift, edge
pixels take a partial shift proportional to alpha, and background pixels
(alpha == 0) are untouched exactly. ``strength == 0`` is an exact identity.
"""

import math

import numpy as np

from auto_selftape_agent.compositing.blend import clip_round, validate_alpha, validate_rgb

MAX_SHIFT = 40.0


def match_subject_color(
    frame_rgb: np.ndarray,
    background_rgb: np.ndarray,
    alpha: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Shift subject colours toward the background ambient mean.

    ``strength`` must be in [0, 1] (else ``ValueError``); 0 returns an exact
    copy of ``frame_rgb``. See the module docstring for the exact formula.
    """
    frame = validate_rgb("frame_rgb", frame_rgb)
    background = validate_rgb("background_rgb", background_rgb)
    if frame.shape != background.shape:
        raise ValueError(
            f"frame_rgb and background_rgb must share HxWx3 shape, got "
            f"{frame.shape} vs {background.shape}"
        )
    height, width = int(frame.shape[0]), int(frame.shape[1])
    matte = validate_alpha(alpha, height, width)
    strength = float(strength)
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if strength == 0.0:
        return np.array(frame, copy=True)

    frame_f = frame.astype(np.float32)
    background_f = background.astype(np.float32)

    ambient_mask = matte < 0.1
    if bool(ambient_mask.any()):
        ambient = background_f[ambient_mask].mean(axis=0, dtype=np.float64)
    else:
        ambient = background_f.reshape(-1, 3).mean(axis=0, dtype=np.float64)

    subject_mask = matte > 0.9
    if not bool(subject_mask.any()):
        subject_mask = matte > 0.5
    if not bool(subject_mask.any()):
        return np.array(frame, copy=True)
    subject = frame_f[subject_mask].mean(axis=0, dtype=np.float64)

    delta = (np.clip(ambient - subject, -MAX_SHIFT, MAX_SHIFT) * strength).astype(np.float32)
    return clip_round(frame_f + matte[:, :, None] * delta[None, None, :])


__all__ = ["match_subject_color"]
