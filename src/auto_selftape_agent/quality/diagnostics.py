"""Diagnostic PNG writing: frames, masks and before/after panels."""

from pathlib import Path

import numpy as np
from PIL import Image


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        if np.issubdtype(arr.dtype, np.floating):
            grey = np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0
            grey = np.rint(grey).astype(np.uint8)
        else:
            grey = arr.astype(np.uint8)
        return np.repeat(grey[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if np.issubdtype(arr.dtype, np.floating):
            return np.clip(np.rint(arr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        return arr.astype(np.uint8)
    raise ValueError(f"expected 2D grey or HxWx3 RGB image, got shape {arr.shape}")


def save_png(image: np.ndarray, path: Path) -> Path:
    """Save a greyscale (float 0..1 or uint8 2D) or RGB uint8 image as PNG."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgb = _to_uint8_rgb(np.asarray(image))
    Image.fromarray(rgb, mode="RGB").save(target, format="PNG")
    return target


def make_before_after(original: np.ndarray, composite: np.ndarray) -> np.ndarray:
    """Return uint8 RGB ``original | composite`` side-by-side.

    Composite is resized to the original size when shapes differ.
    """
    left = _to_uint8_rgb(np.asarray(original))
    right = _to_uint8_rgb(np.asarray(composite))
    if right.shape != left.shape:
        right = np.asarray(
            Image.fromarray(right).resize((left.shape[1], left.shape[0]), Image.BILINEAR)
        )
    return np.hstack([left, right]).astype(np.uint8)


def save_diagnostics(
    diagnostics_dir: Path,
    index: int,
    *,
    original: np.ndarray,
    raw_alpha: np.ndarray,
    refined_alpha: np.ndarray,
    composite: np.ndarray,
) -> dict[str, Path]:
    """Write the five diagnostic PNGs for frame ``index``; return their paths."""
    d = Path(diagnostics_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = {
        "original": save_png(original, d / f"original_frame_{index}.png"),
        "raw_mask": save_png(raw_alpha, d / f"raw_mask_{index}.png"),
        "refined_mask": save_png(refined_alpha, d / f"refined_mask_{index}.png"),
        "composite": save_png(composite, d / f"composite_frame_{index}.png"),
        "before_after": save_png(
            make_before_after(original, composite), d / f"before_after_{index}.png"
        ),
    }
    return paths
