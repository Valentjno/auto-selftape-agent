"""Video probing via ffprobe (pinned interface).

``probe_video`` runs ``ffprobe -show_format -show_streams -of json`` and
returns a :class:`VideoInfo`. fps comes from ``avg_frame_rate`` (falling
back to ``r_frame_rate``, then to a documented 25.0 when both are
missing/zero), ``frame_count`` from the video stream's ``nb_frames``
when present (else ``None``), and duration from the format entry
(falling back to the video stream duration).

Errors: a missing input file, a missing ffprobe binary, an ffprobe
failure, invalid JSON, or a file with no video stream all raise
:class:`VideoProbeError` with an actionable message.
"""

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class VideoProbeError(Exception):
    """Raised when a video file cannot be probed (see module docstring)."""


@dataclass
class VideoInfo:
    path: Path
    codec: str
    width: int
    height: int
    fps: float
    frame_count: int | None
    duration_s: float
    has_audio: bool


def _parse_rate(value: object) -> float | None:
    """Parse an ffprobe frame-rate string like ``"30000/1001"`` to float."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        try:
            num = float(numerator)
            den = float(denominator)
        except ValueError:
            return None
        if den == 0 or num == 0:
            return None
        return num / den
    try:
        rate = float(text)
    except ValueError:
        return None
    return rate if rate > 0 else None


def _parse_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value))
    except ValueError:
        return None


def _parse_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def run_ffprobe_json(path: Path) -> dict:
    """Run ffprobe (format+streams JSON) on ``path``; shared by probe/audio.

    Raises :class:`VideoProbeError` when ffprobe is not on PATH, fails to
    run, exits non-zero, or returns invalid JSON. Callers that need a
    different exception type (``video.audio`` raises ``RuntimeError``) map
    this error at their boundary.
    """
    path = Path(path)
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise VideoProbeError(
            "ffprobe not found on PATH; install ffmpeg (provides ffmpeg+ffprobe) "
            "and make sure it is on PATH, then retry"
        )
    try:
        proc = subprocess.run(
            [ffprobe, "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoProbeError(f"failed to run ffprobe for {path}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise VideoProbeError(
            f"ffprobe failed for {path}: {detail or f'exit code {proc.returncode}'}"
        )
    try:
        data = json.loads(proc.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise VideoProbeError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def probe_video(path: Path) -> VideoInfo:
    """Probe ``path`` with ffprobe and return its :class:`VideoInfo`.

    Raises :class:`VideoProbeError` when the file does not exist, when
    ffprobe is not on PATH, when ffprobe fails, or when the file has
    no video stream.
    """
    path = Path(path)
    if not path.is_file():
        raise VideoProbeError(f"video file not found: {path}")

    data = run_ffprobe_json(path)
    streams = data.get("streams") or []
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video_stream is None:
        raise VideoProbeError(f"no video stream found in {path}")

    width = _parse_int(video_stream.get("width"))
    height = _parse_int(video_stream.get("height"))
    if width is None or height is None:
        raise VideoProbeError(f"ffprobe did not report dimensions for {path}")

    fps = (
        _parse_rate(video_stream.get("avg_frame_rate"))
        or _parse_rate(video_stream.get("r_frame_rate"))
        or 25.0
    )

    format_info = data.get("format") or {}
    duration_s = _parse_float(format_info.get("duration"))
    if duration_s is None:
        duration_s = _parse_float(video_stream.get("duration"))
    if duration_s is None:
        duration_s = 0.0

    return VideoInfo(
        path=path,
        codec=str(video_stream.get("codec_name") or "unknown"),
        width=width,
        height=height,
        fps=float(fps),
        frame_count=_parse_int(video_stream.get("nb_frames")),
        duration_s=float(duration_s),
        has_audio=any(stream.get("codec_type") == "audio" for stream in streams),
    )
