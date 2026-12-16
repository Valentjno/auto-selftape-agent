"""Unit tests for ``video.probe`` (ffprobe JSON parsing, no real media needed).

The ffprobe subprocess is mocked with canned JSON so fps-fallback and
error paths are deterministic. The missing-ffprobe path is tested by
mocking ``shutil.which`` to return ``None``.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_selftape_agent.video.probe import VideoProbeError, probe_video


def _payload(
    video_overrides: dict | None = None,
    *,
    has_audio: bool = True,
    format_duration: str | None = "4.100000",
) -> dict:
    video: dict = {
        "codec_name": "h264",
        "codec_type": "video",
        "width": 320,
        "height": 240,
        "avg_frame_rate": "30000/1001",
        "r_frame_rate": "30000/1001",
        "nb_frames": "123",
        "duration": "4.100000",
    }
    if video_overrides:
        for key, value in video_overrides.items():
            if value is None:
                video.pop(key, None)
            else:
                video[key] = value
    streams = [video]
    if has_audio:
        streams.append({"codec_name": "aac", "codec_type": "audio", "duration": "4.100000"})
    data: dict = {"streams": streams}
    if format_duration is not None:
        data["format"] = {"duration": format_duration}
    return data


def _install_fake_ffprobe(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict | None = None,
    *,
    returncode: int = 0,
    stderr: str = "",
    stdout: str | None = None,
) -> None:
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/fake/ffprobe" if name == "ffprobe" else None,
    )

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            returncode=returncode,
            stdout=json.dumps(payload) if stdout is None else stdout,
            stderr=stderr,
        )

    monkeypatch.setattr("auto_selftape_agent.video.probe.subprocess.run", fake_run)


def _dummy_file(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"fake media bytes (ffprobe is mocked in these tests)")
    return path


def test_probe_video_missing_ffprobe_raises_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: None)

    with pytest.raises(VideoProbeError) as excinfo:
        probe_video(path)

    message = str(excinfo.value)
    assert "ffprobe not found on PATH" in message
    assert "install ffmpeg" in message


def test_probe_video_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoProbeError, match="video file not found"):
        probe_video(tmp_path / "does-not-exist.mp4")


def test_probe_video_parses_ffprobe_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _dummy_file(tmp_path)
    # Stream duration deliberately differs from the format duration so the
    # precedence assertion below can actually tell them apart.
    _install_fake_ffprobe(monkeypatch, _payload(video_overrides={"duration": "9.900000"}))

    info = probe_video(path)

    assert info.path == path
    assert info.codec == "h264"
    assert info.width == 320
    assert info.height == 240
    assert info.fps == pytest.approx(30000 / 1001)
    assert info.frame_count == 123
    # Format duration (4.1) takes precedence over the stream duration (9.9).
    assert info.duration_s == pytest.approx(4.1)
    assert info.has_audio is True


def test_probe_video_fps_falls_back_to_r_frame_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(
        monkeypatch,
        _payload({"avg_frame_rate": "0/0", "r_frame_rate": "25/1"}),
    )

    info = probe_video(path)

    assert info.fps == pytest.approx(25.0)


def test_probe_video_fps_falls_back_to_25_when_both_rates_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(
        monkeypatch,
        _payload({"avg_frame_rate": "0/0", "r_frame_rate": "0/0"}),
    )

    info = probe_video(path)

    assert info.fps == pytest.approx(25.0)


def test_probe_video_duration_from_stream_and_no_frame_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(
        monkeypatch,
        _payload(
            {"nb_frames": None, "duration": "3.500000"},
            has_audio=False,
            format_duration=None,
        ),
    )

    info = probe_video(path)

    assert info.duration_s == pytest.approx(3.5)
    assert info.frame_count is None
    assert info.has_audio is False


def test_probe_video_no_video_stream_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(
        monkeypatch,
        {"streams": [{"codec_name": "aac", "codec_type": "audio"}]},
    )

    with pytest.raises(VideoProbeError, match="no video stream"):
        probe_video(path)


def test_probe_video_ffprobe_failure_raises_with_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(monkeypatch, returncode=1, stderr="moov atom not found", stdout="")

    with pytest.raises(VideoProbeError, match="moov atom not found"):
        probe_video(path)


def test_probe_video_invalid_json_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _dummy_file(tmp_path)
    _install_fake_ffprobe(monkeypatch, stdout="not json")

    with pytest.raises(VideoProbeError):
        probe_video(path)
