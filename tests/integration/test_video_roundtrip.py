"""Integration tests for video probe/IO and the audio-preserving round-trip.

Fixtures are generated at test time with ffmpeg (``testsrc2`` + a sine
tone, 160x120, 15 fps, 2 s) into ``tmp_path`` -- no media files are
committed. Tests skip only when the ffmpeg/ffprobe binaries are truly
missing from PATH.
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from auto_selftape_agent.video.audio import mux_audio
from auto_selftape_agent.video.probe import probe_video
from auto_selftape_agent.video.reader import iter_frames
from auto_selftape_agent.video.writer import write_video

WIDTH = 160
HEIGHT = 120
FPS = 15
DURATION_S = 2
EXPECTED_FRAMES = FPS * DURATION_S  # 30


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or shutil.which("ffprobe") is None:
        pytest.skip(
            "ffmpeg/ffprobe not found on PATH; install ffmpeg (provides "
            "ffmpeg+ffprobe) to run the video integration tests"
        )
    return ffmpeg


def _video_encode_args(ffmpeg: str) -> list[str]:
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    codec = "libx264" if " libx264 " in proc.stdout else "mpeg4"
    return ["-c:v", codec, "-pix_fmt", "yuv420p"]


def _generate(path: Path, *, with_audio: bool) -> None:
    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}:duration={DURATION_S}",
    ]
    if with_audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={DURATION_S}",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-shortest",
        ]
    cmd += _video_encode_args(ffmpeg)
    cmd.append(str(path))
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _generate_vfr(path: Path) -> None:
    """Generate a true-VFR mp4: 1 s at 20 fps concatenated with 2 s at 5 fps.

    The concat filter (with ``-fps_mode vfr``) preserves the piecewise
    timestamps: 20 frames at 0.05 s intervals, then 10 frames at 0.2 s
    intervals (30 frames total). ``avg_frame_rate`` is therefore well
    below ``r_frame_rate``.
    """
    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={WIDTH}x{HEIGHT}:rate=20:duration=1",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={WIDTH}x{HEIGHT}:rate=5:duration=2",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-fps_mode",
        "vfr",
        *_video_encode_args(ffmpeg),
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_probe_generated_mp4_with_audio(tmp_path: Path) -> None:
    src = tmp_path / "with_audio.mp4"
    _generate(src, with_audio=True)

    info = probe_video(src)

    assert info.codec in {"h264", "mpeg4"}
    assert info.width == WIDTH
    assert info.height == HEIGHT
    assert info.fps == pytest.approx(FPS, abs=0.1)
    assert info.duration_s == pytest.approx(DURATION_S, abs=0.15)
    assert info.has_audio is True
    assert info.frame_count == EXPECTED_FRAMES


def test_roundtrip_preserves_metadata_and_merges_audio(tmp_path: Path) -> None:
    src = tmp_path / "original.mp4"
    _generate(src, with_audio=True)
    original = probe_video(src)

    frames = list(iter_frames(src))
    assert len(frames) == EXPECTED_FRAMES
    assert frames[0].shape == (HEIGHT, WIDTH, 3)
    assert frames[0].dtype == np.uint8

    rewritten = tmp_path / "rewritten" / "video_only.mp4"
    write_video(frames, original.fps, (original.width, original.height), rewritten)

    out = tmp_path / "final.mp4"
    assert mux_audio(rewritten, src, out) is True

    result = probe_video(out)
    assert result.width == original.width
    assert result.height == original.height
    assert result.fps == pytest.approx(original.fps, abs=0.1)
    assert abs(result.duration_s - original.duration_s) <= 0.1
    assert result.has_audio is True
    assert result.frame_count == original.frame_count
    # The writer must not drop or duplicate frames.
    assert len(list(iter_frames(out))) == len(frames)


def test_roundtrip_no_audio_returns_false_and_stays_valid(tmp_path: Path) -> None:
    src = tmp_path / "silent.mp4"
    _generate(src, with_audio=False)
    original = probe_video(src)
    assert original.has_audio is False

    frames = list(iter_frames(src))
    rewritten = tmp_path / "rewritten.mp4"
    write_video(frames, original.fps, (original.width, original.height), rewritten)

    out = tmp_path / "final.mp4"
    # Warning-not-error contract: no exception, returns False, and the
    # video-only output is still a valid, probeable file.
    assert mux_audio(rewritten, src, out) is False

    result = probe_video(out)
    assert result.has_audio is False
    assert result.width == original.width
    assert result.height == original.height
    assert result.fps == pytest.approx(original.fps, abs=0.1)
    assert abs(result.duration_s - original.duration_s) <= 0.1
    assert result.frame_count == original.frame_count
    assert len(list(iter_frames(out))) == len(frames)


def test_vfr_input_roundtrips_at_constant_avg_fps(tmp_path: Path) -> None:
    """VFR inputs are normalised to constant fps = ffprobe ``avg_frame_rate``.

    The generated fixture is genuinely variable-rate (frame intervals
    of both ~0.05 s and ~0.2 s). Reading it sequentially and rewriting
    at the avg fps must preserve the frame count, dimensions, and
    duration (within 0.1 s, about one avg frame period).
    """
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe not found on PATH")
    src = tmp_path / "vfr.mp4"
    _generate_vfr(src)

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pts = [float(line.strip().rstrip(",")) for line in proc.stdout.splitlines() if line.strip()]
    intervals = {round(b - a, 2) for a, b in zip(pts, pts[1:], strict=False)}
    assert 0.05 in intervals
    assert 0.2 in intervals

    original = probe_video(src)
    frames = list(iter_frames(src))
    assert original.frame_count == len(frames)

    rewritten = tmp_path / "vfr_rewritten.mp4"
    write_video(frames, original.fps, (original.width, original.height), rewritten)

    result = probe_video(rewritten)
    assert result.width == original.width
    assert result.height == original.height
    assert result.fps == pytest.approx(original.fps, abs=0.1)
    assert abs(result.duration_s - original.duration_s) <= 0.1
    assert result.frame_count == original.frame_count
    assert len(list(iter_frames(rewritten))) == len(frames)


def test_iter_frames_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        iter_frames(tmp_path / "does-not-exist.mp4")


def test_write_video_creates_parent_dirs(tmp_path: Path) -> None:
    frames = [np.full((HEIGHT, WIDTH, 3), fill, dtype=np.uint8) for fill in (10, 20, 30)]
    out = tmp_path / "nested" / "deeper" / "out.mp4"

    write_video(frames, 15.0, (WIDTH, HEIGHT), out)

    assert out.is_file()
    read_back = list(iter_frames(out))
    assert len(read_back) == 3
    assert read_back[0].shape == (HEIGHT, WIDTH, 3)
    assert read_back[0].dtype == np.uint8


def test_rgb_channel_order_preserved_through_writer_and_reader(tmp_path: Path) -> None:
    # Distinct R/G/B values: a channel swap in either conversion site
    # (BGR<->RGB must happen only inside reader.py/writer.py) fails here.
    rgb = (200, 40, 90)
    frames = [np.full((HEIGHT, WIDTH, 3), rgb, dtype=np.uint8) for _ in range(3)]
    out = tmp_path / "color.mp4"

    write_video(frames, 15.0, (WIDTH, HEIGHT), out)
    read_back = list(iter_frames(out))

    assert len(read_back) == 3
    mean_rgb = read_back[0].reshape(-1, 3).mean(axis=0)
    assert mean_rgb == pytest.approx(rgb, abs=12)


def test_write_video_rejects_empty_and_mismatched_frames(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no frames"):
        write_video([], 15.0, (WIDTH, HEIGHT), tmp_path / "empty.mp4")

    good = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    wrong = np.zeros((60, 80, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="expected frame shape"):
        write_video([good, wrong], 15.0, (WIDTH, HEIGHT), tmp_path / "bad.mp4")
