"""Final encoding: H.264 (libx264) pipe encode + audio mux.

The shipped video is encoded by piping raw RGB uint8 frames to
``ffmpeg -f rawvideo -pix_fmt rgb24 -s WxH -r FPS -i -`` with
``-c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p`` — no generation
loss from an OpenCV intermediate, and CRF 18 is the documented quality
setting. Odd dimensions are padded up to the next even size with
``-vf pad=ceil(iw/2)*2:ceil(ih/2)*2`` (yuv420p requirement), so an odd
input yields an output up to 1px wider/taller.

Fallback: if ``libx264`` is absent from ``ffmpeg -encoders`` the frames
are written with the OpenCV ``mp4v`` writer instead (video.writer) and
``encode_frames`` returns ``EncodeResult(fell_back=True)`` so the
pipeline can record the fallback in the run report; odd dimensions on
the libx264 path return ``padded=True``. (The diagnostics-only
``alpha_preview.mp4`` always stays mp4v — see rendering.pipeline.)

``encode_output`` then muxes the input audio (stream copy) onto the
encoded temp video, or moves it into place when there is no audio.
"""

import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from auto_selftape_agent.video.audio import mux_audio
from auto_selftape_agent.video.writer import write_video

__all__ = ["EncodeError", "EncodeResult", "encode_frames", "encode_output"]


@dataclass(frozen=True)
class EncodeResult:
    """Outcome of :func:`encode_frames`.

    ``fell_back``: True when libx264 was unavailable and the OpenCV mp4v
    writer was used instead. ``padded``: True when odd input dimensions
    were padded up to even size for H.264/yuv420p (libx264 path only).
    """

    fell_back: bool = False
    padded: bool = False


CRF = 18
PRESET = "medium"


class EncodeError(RuntimeError):
    """Raised when frame encoding fails (temp file already cleaned up)."""


def _has_libx264() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "libx264" in (proc.stdout or "") and proc.returncode == 0


def _tail(log_path: Path, limit: int = 500) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()


def _cleanup(proc, log_handle, log_path: Path, temp_path: Path) -> None:
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
    except Exception:
        pass
    try:
        if log_handle is not None:
            log_handle.close()
    except Exception:
        pass
    temp_path.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)


def encode_frames(
    frames: Iterable[np.ndarray],
    temp_path: Path,
    *,
    fps: float,
    size: tuple[int, int],
) -> EncodeResult:
    """Encode RGB ``frames`` to ``temp_path``.

    Returns an :class:`EncodeResult`: ``fell_back`` is True iff the mp4v
    fallback was used; ``padded`` is True iff odd dimensions were padded
    to even size on the libx264 path.

    Frames must be uint8 ``HxWx3`` arrays of exactly ``size=(width, height)``.
    Raises :class:`EncodeError` (temp/logs cleaned) on shape mismatch,
    empty stream, broken pipe, or ffmpeg failure (stderr tail included).
    """
    temp_path = Path(temp_path)
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise EncodeError(f"size must be positive (width, height), got {size!r}")
    fps_value = float(fps)
    if fps_value <= 0:
        raise EncodeError(f"fps must be positive, got {fps!r}")
    temp_path.parent.mkdir(parents=True, exist_ok=True)

    if not _has_libx264():
        try:
            write_video(frames, fps_value, (width, height), temp_path)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise EncodeError(f"mp4v fallback encode failed: {exc}") from exc
        return EncodeResult(fell_back=True, padded=False)

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None  # _has_libx264() implies ffmpeg exists
    log_path = temp_path.with_name(temp_path.name + ".ffmpeg.log")
    log_handle = open(log_path, "w+b")  # noqa: SIM115 - closed in encode_frames paths
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        repr(fps_value),
        "-i",
        "-",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-crf",
        str(CRF),
        "-preset",
        PRESET,
        "-pix_fmt",
        "yuv420p",
        str(temp_path),
    ]
    proc = None
    count = 0
    expected_shape = (height, width, 3)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log_handle,
        )
        for frame in frames:
            arr = np.asarray(frame)
            if arr.shape != expected_shape or arr.dtype != np.uint8:
                _cleanup(proc, log_handle, log_path, temp_path)
                raise EncodeError(
                    f"expected frame shape {expected_shape} uint8, "
                    f"got shape {arr.shape} dtype {arr.dtype}"
                )
            try:
                proc.stdin.write(arr.tobytes())
            except (BrokenPipeError, OSError) as exc:
                tail = _tail(log_path)
                _cleanup(proc, log_handle, log_path, temp_path)
                raise EncodeError(
                    f"ffmpeg encode failed (broken pipe after {count} frames): {exc}; "
                    f"stderr tail: {tail}"
                ) from exc
            count += 1
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        returncode = proc.wait()
        log_handle.close()
        log_handle = None
        if returncode != 0:
            tail = _tail(log_path)
            temp_path.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)
            raise EncodeError(f"ffmpeg encode failed (exit {returncode}); stderr tail: {tail}")
        if count == 0:
            temp_path.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)
            raise EncodeError("no frames provided to encode_frames")
        log_path.unlink(missing_ok=True)
        return EncodeResult(fell_back=False, padded=(width % 2 == 1 or height % 2 == 1))
    except EncodeError:
        raise
    except Exception as exc:
        tail = _tail(log_path)
        _cleanup(proc, log_handle, log_path, temp_path)
        raise EncodeError(f"ffmpeg encode failed: {exc}; stderr tail: {tail}") from exc


def encode_output(
    temp_path: Path,
    input_path: Path,
    output_path: Path,
    *,
    has_audio: bool,
    preserve_audio: bool = True,
) -> bool:
    """Produce ``output_path`` from the encoded (silent) ``temp_path`` video.

    When the input has audio and preservation is on, the input audio is
    stream-copied onto the encoded video via :func:`mux_audio`.
    Otherwise the temp file is moved into place. Returns True when audio
    was muxed. Parent directories are created.
    """
    temp_path = Path(temp_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if has_audio and preserve_audio:
        return bool(mux_audio(temp_path, Path(input_path), output_path))
    shutil.move(str(temp_path), str(output_path))
    return False
