"""Matting interfaces (single home): the ``AlphaModel`` protocol + preview.

``AlphaModel`` is the pinned interface from ``IMPLEMENTATION_PLAN.md``:

- ``load(checkpoint, device)`` loads weights onto a device;
- ``predict_alpha(frame_rgb, device)`` takes a uint8 RGB ``HxWx3`` frame
  (callers may pass frames larger than the inference size; adapters resize
  internally) and returns a float32 ``HxW`` alpha in ``[0, 1]`` at exactly
  the input frame's size.

``export_alpha_preview`` also lives here (rather than in ``modnet.py``) so the
preview helper stays importable without torch; ``matting.modnet`` re-exports
it for callers that expect it next to the adapter.
"""

from pathlib import Path
from typing import Protocol

import numpy as np


class AlphaModel(Protocol):
    """Common adapter protocol for portrait matting models."""

    name: str

    def load(self, checkpoint: Path, device: str) -> None: ...

    def predict_alpha(self, frame_rgb: np.ndarray, device: str) -> np.ndarray:
        """Return float32 alpha ``HxW`` in ``[0, 1]`` for an RGB frame.

        ``frame_rgb`` is uint8 ``HxWx3`` (already <= max_long_edge by caller
        contract in the plan, though adapters resize internally regardless);
        the returned alpha has the same ``HxW`` as the input frame.
        """
        ...


def export_alpha_preview(frame_rgb: np.ndarray, alpha: np.ndarray, path: Path) -> Path:
    """Write a three-panel diagnostic PNG: ``frame | alpha-grey | on-magenta``.

    Panels are side by side at the frame's native size, so the output is
    ``3*W x H``. The third panel composites the original frame over solid
    magenta ``(255, 0, 255)`` -- missing subject pixels and chewed hair
    edges show up immediately against it. Parent directories are created.
    Returns the path written.
    """
    from PIL import Image

    frame = np.asarray(frame_rgb)
    matte = np.asarray(alpha)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame_rgb must be HxWx3, got shape {frame.shape}")
    if matte.shape != frame.shape[:2]:
        raise ValueError(f"alpha shape {matte.shape} does not match frame shape {frame.shape[:2]}")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame_rgb must be uint8, got {frame.dtype}")

    clipped = np.clip(matte.astype(np.float32), 0.0, 1.0)
    alpha_grey = np.repeat((clipped * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    magenta = np.array([255, 0, 255], dtype=np.float32)
    composite = (
        clipped[:, :, None] * frame.astype(np.float32) + (1.0 - clipped[:, :, None]) * magenta
    ).astype(np.uint8)
    preview = np.hstack([frame, alpha_grey, composite])

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview).save(target, format="PNG")
    return target


__all__ = ["AlphaModel", "export_alpha_preview"]
