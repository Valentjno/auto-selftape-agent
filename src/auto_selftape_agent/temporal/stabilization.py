"""Causal temporal stabilization of alpha mattes (streaming EMA).

Pinned interface (Task 5): ``stabilize_masks`` applies causal exponential
smoothing in alpha space -- no future frames, one frame of state -- and
``mask_variation`` measures mean consecutive-frame ``|delta alpha|``.

Recurrence (see :mod:`auto_selftape_agent.temporal.smoothing` for the step):

    out_0 = raw_0
    out_t = (1 - strength) * raw_t + strength * out_{t-1}

``strength`` in ``[0, 1]``: 0 is an exact passthrough, 1 holds the first
frame constant. Outputs are float32, clipped to ``[0, 1]``, and yielded as
independent copies so a caller mutating a yielded frame cannot corrupt the
stream state. The input iterable is consumed lazily, one frame per output;
it is never materialized.

Optical-flow contingency -- DECIDED BY MEASUREMENT (Task 5): no
``optical_flow.py`` ships. On the real-clip gate (Pexels demo, MODNet
photographic at 768 px, frames 100-129, refined alphas, variation
0.007884): plain EMA at strength 0.5 gives 0.006966 (-11.6%, fails the
>= 20% bar), but at strength 0.7 gives 0.006083 (-22.8%) with mean
subject-fraction drift 0.0034 (<= 0.02) -- PASS within the allowed
strength range, so per the pre-flight ruling the flow variant is not
built. A throwaway Farneback flow-warped EMA prototype (unshipped)
measured only -2.9% at 0.5 / -4.9% at 0.7: warping the previous matte
forward preserves genuine motion deltas, which this metric counts.
Lag measurement (post-Task 8 follow-up, demo frames 150-189, refined
alphas): plain EMA at strength 0.7 reduces variation by 24.3% but its
error against the raw matte at genuinely moving pixels
(``|raw_t - raw_{t-1}| > 0.3``) is 0.44 -- the matte trails the subject
by ~2 frames, visible as a shadow/fringe hugging the moving face. The
shipped step is therefore motion-adaptive (see ``smoothing``): at
strength 0.85 it keeps the flicker reduction (-25.1% variation) while
cutting the motion-pixel error to 0.28. ``strength == 1.0`` remains the
pinned plain-EMA boundary (constant first frame). Settings default is
0.85; ``temporal_strength`` stays user tunable.
"""

from collections.abc import Iterable, Iterator

import numpy as np

from auto_selftape_agent.temporal.smoothing import _adaptive_ema_step


def _validate_strength(strength: float) -> float:
    try:
        value = float(strength)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"strength must be a number in [0, 1], got {strength!r}") from exc
    if not 0.0 <= value <= 1.0:  # also rejects NaN
        raise ValueError(f"strength must be in [0, 1], got {value}")
    return value


def _validated_frame(frame: np.ndarray, expected_shape: tuple[int, ...] | None) -> np.ndarray:
    matte = np.asarray(frame)
    if matte.ndim != 2:
        raise ValueError(f"alpha must be 2D HxW, got shape {matte.shape}")
    if expected_shape is not None and matte.shape != expected_shape:
        raise ValueError(
            f"alpha shape changed mid-stream: expected {expected_shape}, got {matte.shape}"
        )
    return np.clip(matte.astype(np.float32, copy=False), 0.0, 1.0).astype(np.float32, copy=False)


def stabilize_masks(alphas: Iterable[np.ndarray], strength: float) -> Iterator[np.ndarray]:
    """Causally EMA-smooth a stream of HxW alpha mattes.

    ``out_0 = raw_0``; ``out_t = (1-strength)*raw_t + strength*out_{t-1}``
    with a per-pixel motion-adaptive strength (see ``smoothing``): pixels
    whose coverage changed sharply this frame trust ``raw_t`` so moving
    edges do not lag, static pixels get the full ``strength`` smoothing.
    ``strength`` must be in ``[0, 1]`` (``ValueError`` otherwise, raised
    immediately without consuming the input): 0 = identity passthrough,
    1 = constant first frame (plain EMA boundary, adaptivity disabled).
    Lazy generator semantics: the input is pulled one frame at a time as
    outputs are consumed. Every frame must be 2D with a consistent shape
    (``ValueError`` on mismatch). Outputs are float32, clipped to
    ``[0, 1]``, and are independent copies.
    """
    blend = _validate_strength(strength)

    def _generate() -> Iterator[np.ndarray]:
        previous: np.ndarray | None = None
        shape: tuple[int, ...] | None = None
        for frame in alphas:
            raw = _validated_frame(frame, shape)
            if shape is None:
                shape = raw.shape
            if previous is None or blend == 0.0:
                current = raw
            else:
                current = _adaptive_ema_step(previous, raw, blend)
            previous = current
            yield current.copy()

    return _generate()


def mask_variation(alphas: Iterable[np.ndarray]) -> float:
    """Mean ``|delta alpha|`` over consecutive pairs (pixels and pairs).

    Returns ``0.0`` for streams with fewer than two frames. Frames must be
    2D with a consistent shape (``ValueError`` otherwise). The stream is
    consumed lazily, one frame at a time.
    """
    total = 0.0
    pairs = 0
    pixels = 0
    previous: np.ndarray | None = None
    shape: tuple[int, ...] | None = None
    for frame in alphas:
        current = _validated_frame(frame, shape)
        if shape is None:
            shape = current.shape
            pixels = int(current.size)
        if previous is not None:
            diff = np.abs(current - previous)
            total += float(diff.sum(dtype=np.float64))
            pairs += 1
        previous = current
    if pairs == 0 or pixels == 0:
        return 0.0
    return float(total / (pairs * pixels))


__all__ = ["mask_variation", "stabilize_masks"]
