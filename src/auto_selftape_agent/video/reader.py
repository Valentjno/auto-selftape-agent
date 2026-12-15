"""Video frame reading.

Pinned in-memory frame format everywhere downstream of this module:
``uint8`` arrays of shape ``(HxWx3)`` in **RGB** channel order.
OpenCV decodes to BGR, so the BGR->RGB conversion happens ONLY inside
this module (and the reverse conversion only inside ``writer.py``);
callers must never see BGR frames.

Frames are yielded sequentially in file order. VFR inputs are not
resampled here: downstream rewrites normalise them to a constant
fps equal to ``VideoInfo.fps`` (the ffprobe ``avg_frame_rate``).
"""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def iter_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield frames of the video at ``path`` as uint8 RGB ``(HxWx3)`` arrays.

    Raises ``FileNotFoundError`` immediately (before iteration) when
    ``path`` does not exist, and ``ValueError`` when the file exists
    but cannot be opened as a video.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"video file not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video file: {path}")

    def _generate() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                # The ONLY BGR->RGB conversion site in the codebase.
                yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()

    return _generate()
