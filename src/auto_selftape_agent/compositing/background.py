"""Background sources: the procedural default studio, image/video loading.

``generate_default_studio`` lives here (pre-flight ruling for Task 6): a
deterministic, original, procedurally generated warm-grey studio wall. It is
a pure function of ``(width, height)`` -- same size always yields identical
pixels and identical PNG bytes (no randomness, no timestamps).

``iter_background`` is the frame source consumed by the pipeline (Task 8):
it always yields exactly ``ceil(fps * duration_s)`` uint8 RGB frames at the
requested ``(width, height)``, cover-fitted (CSS ``background-size: cover``
semantics: scale to fill, centre-crop the overflow -- never stretched).

- Image backgrounds (``.png/.jpg/.jpeg/.webp/.bmp``): the cover-fitted image
  is yielded unchanged for every frame.
- Video backgrounds (``.mp4/.mov/.mkv/.webm``): frames are resampled to the
  constant target ``fps`` by previous-frame-hold stepping (source frame
  ``floor(i * src_fps / fps)``, documented below), looped when shorter
  than ``duration_s`` and trimmed when longer.

``blur_background`` is the optional background-softening helper used by the
lighting orchestration (``apply_look``); strength 0 is an exact identity.
"""

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm"})


# ---------------------------------------------------------------------------
# Default studio generator
# ---------------------------------------------------------------------------


def _default_studio_array(width: int, height: int) -> np.ndarray:
    """Warm-grey wall: vertical gradient + soft radial centre light.

    Formula (all in float, rounded/clipped at the end):

    - base vertical gradient interpolates top ``(148, 140, 132)`` to bottom
      ``(112, 105, 98)`` (warm grey) by row;
    - radial light: centre ``(0.5*w, 0.45*h)``, Gaussian falloff with
      ``sigma = 0.45 * max(w, h)``, adding up to ``(38, 34, 28)`` levels at
      the centre (slightly warm). Corners sit near the base gradient, so the
      centre is measurably brighter than every corner and no pixel approaches
      pure black or white.
    """
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    top = np.array([148.0, 140.0, 132.0])
    bottom = np.array([112.0, 105.0, 98.0])
    base = top[None, None, :] + (bottom - top)[None, None, :] * ys[:, :, None]

    cx, cy = 0.5 * width, 0.45 * height
    sigma = 0.45 * max(width, height)
    grid_x = np.arange(width, dtype=np.float64)[None, :]
    grid_y = np.arange(height, dtype=np.float64)[:, None]
    dist2 = (grid_x - cx) ** 2 + (grid_y - cy) ** 2
    glow = (
        np.exp(-dist2 / (2.0 * sigma**2))[:, :, None] * np.array([38.0, 34.0, 28.0])[None, None, :]
    )
    return np.clip(np.rint(base + glow), 0, 255).astype(np.uint8)


def generate_default_studio(width: int, height: int, path: Path) -> Path:
    """Write the deterministic default-studio PNG to ``path`` (created parents).

    Same ``(width, height)`` always produces byte-identical files.
    Raises ``ValueError`` for non-positive sizes.
    """
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"width/height must be positive, got {width}x{height}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_default_studio_array(width, height), mode="RGB").save(path)
    return path


# ---------------------------------------------------------------------------
# Cover fit
# ---------------------------------------------------------------------------


def _cover_resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Cover-fit an ``HxWx3`` uint8 array to ``(width, height)`` centre-crop.

    Scales (aspect preserved) so both target dims are covered, then crops the
    centre. Uses OpenCV when available (the video path), else Pillow.
    """
    src_h, src_w = int(image.shape[0]), int(image.shape[1])
    if (src_w, src_h) == (width, height):
        return np.ascontiguousarray(image)
    scale = max(width / src_w, height / src_h)
    new_w = max(width, int(math.ceil(src_w * scale)))
    new_h = max(height, int(math.ceil(src_h * scale)))
    try:
        import cv2

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        resized = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR))
    x0 = (new_w - width) // 2
    y0 = (new_h - height) // 2
    return np.ascontiguousarray(resized[y0 : y0 + height, x0 : x0 + width])


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive (w, h), got {size}")
    return width, height


def load_background_image(path: Path, size: tuple[int, int]) -> np.ndarray:
    """Load an image background cover-fitted to ``size=(width, height)``.

    Missing file -> ``FileNotFoundError``; unsupported suffix -> ``ValueError``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Background image not found: {path}")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported background image suffix {path.suffix!r} for {path}; "
            f"expected one of {sorted(IMAGE_SUFFIXES)}"
        )
    width, height = _validate_size(size)
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"))
    return _cover_resize_rgb(rgb, width, height)


# ---------------------------------------------------------------------------
# Frame iteration (image or video background)
# ---------------------------------------------------------------------------


def _iter_video_background(
    path: Path, width: int, height: int, fps: float, count: int
) -> Iterator[np.ndarray]:
    """Yield ``count`` cover-fitted frames resampled to constant ``fps``.

    Nearest-frame stepping (documented simplification): output frame ``i``
    shows source frame ``floor(i * src_fps / fps)`` (the latest source frame
    at or before the output timestamp), wrapping modulo the source length so
    short backgrounds loop. Streaming: frames are advanced sequentially when
    the step is small and the capture is seeked when wrapping or jumping.
    If the container does not report a usable frame count, all frames are
    decoded once into memory as a fallback (exotic containers only).
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open background video: {path}")
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(src_fps) or src_fps <= 0:
            src_fps = float(fps)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        def read_at(index: int) -> np.ndarray | None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                return None
            return _cover_resize_rgb(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), width, height)

        if total <= 0:
            # Fallback: decode everything once, then step/loop over the list.
            frames: list[np.ndarray] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frames.append(
                    _cover_resize_rgb(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), width, height)
                )
            if not frames:
                raise ValueError(f"Background video has no readable frames: {path}")
            total = len(frames)
            step = src_fps / float(fps)
            for i in range(count):
                idx = int(math.floor(i * step)) % total
                yield frames[idx].copy()
            return

        step = src_fps / float(fps)
        current_idx = -1
        current: np.ndarray | None = None
        for i in range(count):
            desired = int(math.floor(i * step)) % total
            if current is None or desired < current_idx or desired - current_idx > 10:
                frame = read_at(desired)
                landed = desired
                if frame is None:  # seek failed: rewind and retry from 0
                    frame = read_at(0)
                    landed = 0
                if frame is None:
                    raise ValueError(f"Background video frame {desired} unreadable: {path}")
                current_idx = landed
                current = frame
            else:
                while current_idx < desired:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        # EOF mid-advance (frame count disagreed): wrap around.
                        frame = read_at(0)
                        if frame is None:
                            raise ValueError(f"Background video unreadable at wrap: {path}")
                        current = frame
                        current_idx = 0
                        break
                    current = _cover_resize_rgb(
                        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), width, height
                    )
                    current_idx += 1
            yield current.copy()  # type: ignore[union-attr]
    finally:
        cap.release()


def iter_background(
    path: Path, size: tuple[int, int], fps: float, duration_s: float
) -> Iterator[np.ndarray]:
    """Yield exactly ``ceil(fps * duration_s)`` background frames at ``size``.

    Image suffix -> the same cover-fitted image every frame. Video suffix ->
    looped/trimmed, fps-resampled cover-fitted frames (see module docstring).
    Unknown suffix -> ``ValueError``; missing file -> ``FileNotFoundError``.
    Validation happens eagerly (on call, not on first ``next``) so pipeline
    errors surface immediately; the returned object is a generator.
    """
    path = Path(path)
    width, height = _validate_size(size)
    fps = float(fps)
    duration_s = float(duration_s)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}")
    if not path.is_file():
        raise FileNotFoundError(f"Background not found: {path}")
    suffix = path.suffix.lower()
    count = int(math.ceil(fps * duration_s)) if duration_s > 0 else 0

    if suffix in IMAGE_SUFFIXES:
        image = load_background_image(path, (width, height))

        def _image_frames() -> Iterator[np.ndarray]:
            for _ in range(count):
                yield image.copy()

        return _image_frames()
    if suffix in VIDEO_SUFFIXES:
        return _iter_video_background(path, width, height, fps, count)
    raise ValueError(
        f"Unsupported background suffix {suffix!r} for {path}; expected an image "
        f"{sorted(IMAGE_SUFFIXES)} or a video {sorted(VIDEO_SUFFIXES)}"
    )


# ---------------------------------------------------------------------------
# Background blur helper (used by lighting.apply_look)
# ---------------------------------------------------------------------------


def blur_background(image_rgb: np.ndarray, strength: float) -> np.ndarray:
    """Gaussian-blur a background; ``strength`` 0..1, 0 is an exact identity.

    Documented scaling: blur radius ``r = 15 * strength`` px, realised as a
    Gaussian with ``sigma = r / 2`` (max sigma 7.5 px at strength 1) via
    OpenCV (Pillow fallback). The subject is unaffected because this runs on
    the background *before* compositing in ``apply_look``.
    """
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got shape {arr.shape}")
    strength = float(strength)
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if strength == 0.0:
        return np.array(arr, copy=True)
    sigma = 15.0 * strength / 2.0
    try:
        import cv2

        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma)
    except ImportError:  # pragma: no cover - cv2 is a base dependency
        from PIL import ImageFilter

        return np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(15.0 * strength)))


__all__ = [
    "IMAGE_SUFFIXES",
    "VIDEO_SUFFIXES",
    "blur_background",
    "generate_default_studio",
    "iter_background",
    "load_background_image",
]
