"""Exact alpha compositing of subject pixels over a background.

Pinned contract (Task 6): ``composite`` performs, per pixel and channel,

    out = round(alpha * fg + (1 - alpha) * bg)   clipped to uint8 0..255

so ``alpha == 0`` reproduces the background *exactly* and ``alpha == 1``
reproduces the foreground (original subject pixels) *exactly*. No colour
correction happens here -- lighting/colour-match steps that run after this
function in :func:`auto_selftape_agent.lighting.apply_look` are separate,
documented, strength-gated operations.
"""

import numpy as np


def validate_rgb(name: str, image: np.ndarray) -> np.ndarray:
    """Return ``image`` as an array, requiring an ``HxWx3`` shape."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must be an HxWx3 RGB array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    return arr


def validate_alpha(alpha: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return ``alpha`` as float32 ``HxW`` (clipped to 0..1), requiring shape."""
    arr = np.asarray(alpha)
    if arr.ndim != 2 or arr.shape != (height, width):
        raise ValueError(
            f"alpha must be HxW matching the frame ({height}x{width}), got shape {arr.shape}"
        )
    return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)


def clip_round(values: np.ndarray) -> np.ndarray:
    """Round to nearest (banker's rounding via ``np.rint``) and clip to uint8.

    Works in float32 (pixel values are exact in float32 up to 2**24) and
    never mutates the caller's array: a float32 working copy is rounded and
    clipped in place before the final uint8 cast.
    """
    arr = np.array(values, dtype=np.float32, copy=True)
    np.rint(arr, out=arr)
    np.clip(arr, 0.0, 255.0, out=arr)
    return arr.astype(np.uint8, copy=False)


def composite(frame_rgb: np.ndarray, background_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Blend ``frame_rgb`` over ``background_rgb`` with float ``alpha``.

    ``frame_rgb``/``background_rgb``: uint8 ``HxWx3`` (same HxW).
    ``alpha``: float ``HxW`` in [0, 1]. Returns uint8 ``HxWx3``.

    Raises ``ValueError`` on any shape mismatch.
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

    # In-place on the owned float32 copies (astype always copies from uint8
    # inputs): out = a*fg + (1-a)*bg without extra full-frame temporaries.
    fg = frame.astype(np.float32)
    bg = background.astype(np.float32)
    a = matte[:, :, None]
    bg *= 1.0 - a
    fg *= a
    fg += bg
    return clip_round(fg)


__all__ = ["clip_round", "composite", "validate_alpha", "validate_rgb"]
