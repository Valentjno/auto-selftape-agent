"""Audio muxing with ffmpeg (stream copy, no re-encoding).

``mux_audio`` copies the (silent) rewritten video stream and the
original source's audio stream into ``out_path``. Both streams use
``-c copy`` and ``-shortest`` is deliberately NOT used: durations are
left as they are. When the source has no audio track this is a
warning-not-error case: a video-only copy is written and ``False``
is returned without raising.
"""

import shutil
import subprocess
from pathlib import Path

from auto_selftape_agent.video.probe import VideoProbeError, run_ffprobe_json


def _has_audio_stream(path: Path) -> bool:
    """Return True when ffprobe reports an audio stream in ``path``.

    Uses the shared ffprobe runner from :mod:`video.probe`; its
    ``VideoProbeError`` is mapped to this module's ``RuntimeError``
    contract at this boundary.
    """
    try:
        data = run_ffprobe_json(path)
    except VideoProbeError as exc:
        raise RuntimeError(str(exc)) from exc
    streams = data.get("streams") or []
    return any(stream.get("codec_type") == "audio" for stream in streams)


def _run_ffmpeg(cmd: list[str]) -> None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"failed to run ffmpeg: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ffmpeg failed: {detail[-2000:]}")


def mux_audio(video_path: Path, source_path: Path, out_path: Path) -> bool:
    """Mux ``source_path``'s audio stream onto ``video_path`` into ``out_path``.

    Returns ``True`` when audio was muxed. When the source has no
    audio track, writes a video-only copy of ``video_path`` to
    ``out_path`` and returns ``False`` (no exception). Raises
    ``FileNotFoundError`` for a missing input and ``RuntimeError``
    when ffmpeg/ffprobe are missing or the mux itself fails.
    """
    video_path = Path(video_path)
    source_path = Path(source_path)
    out_path = Path(out_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    if not source_path.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    if out_path.resolve() in {video_path.resolve(), source_path.resolve()}:
        raise ValueError(
            f"out_path must differ from video_path and source_path (got out_path={out_path})"
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg not found on PATH; install ffmpeg (provides ffmpeg+ffprobe) "
            "and make sure it is on PATH, then retry"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not _has_audio_stream(source_path):
        _run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                str(out_path),
            ]
        )
        return False

    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            str(out_path),
        ]
    )
    return True
