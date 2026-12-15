"""Video frame writing (OpenCV ``VideoWriter``, mp4v codec).

Frames must be ``uint8`` arrays of shape ``(HxWx3)`` in **RGB** order
(the pinned format produced by ``reader.iter_frames``) and exactly
``size=(width, height)``. The RGB->BGR conversion happens ONLY inside
this module (and the reverse conversion only inside ``reader.py``).

Writing is at a constant ``fps``: every input frame is written exactly
once, in order (no frames dropped or duplicated). Callers pass
``VideoInfo.fps`` (ffprobe ``avg_frame_rate``), so VFR inputs are
normalised to that constant fps on rewrite. Parent directories of
``path`` are created as needed.
"""

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np


def write_video(
    frames: Iterable[np.ndarray],
    fps: float,
    size: tuple[int, int],
    path: Path,
) -> None:
    """Write RGB ``frames`` to ``path`` (mp4v) at constant ``fps``.

    ``size`` is ``(width, height)``. Raises ``ValueError`` for a
    non-positive fps/size, an empty frame iterable, or a frame whose
    shape/dtype does not match ``(height, width, 3)`` uint8, and
    ``OSError`` when the output file cannot be opened for writing.
    """
    path = Path(path)
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive (width, height), got {size!r}")
    fps_value = float(fps)
    if fps_value <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")

    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_value,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise OSError(f"could not open video writer for: {path}")

    expected_shape = (height, width, 3)
    count = 0
    try:
        for frame in frames:
            frame_array = np.asarray(frame)
            if frame_array.shape != expected_shape:
                raise ValueError(
                    f"expected frame shape {expected_shape} (HxWx3 RGB), got {frame_array.shape}"
                )
            if frame_array.dtype != np.uint8:
                raise ValueError(f"expected frame dtype uint8, got {frame_array.dtype}")
            # The ONLY RGB->BGR conversion site in the codebase.
            writer.write(cv2.cvtColor(frame_array, cv2.COLOR_RGB2BGR))
            count += 1
    except Exception:
        writer.release()
        path.unlink(missing_ok=True)
        raise
    writer.release()

    if count == 0:
        path.unlink(missing_ok=True)
        raise ValueError("no frames provided to write_video")
