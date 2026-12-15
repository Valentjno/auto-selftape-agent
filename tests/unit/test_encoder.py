import shutil

import numpy as np
import pytest

from auto_selftape_agent.rendering import encoder as enc
from auto_selftape_agent.video.probe import probe_video

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required",
)


def _frames(n=6, h=48, w=64):
    for i in range(n):
        yield np.full((h, w, 3), i * 30, dtype=np.uint8)


def test_encode_frames_h264(tmp_path):
    out = tmp_path / "enc.mp4"
    result = enc.encode_frames(_frames(), out, fps=10.0, size=(64, 48))
    assert result.fell_back is False
    assert result.padded is False
    info = probe_video(out)
    assert info.codec == "h264"
    assert info.frame_count == 6


def test_encode_frames_odd_dimensions_padded_to_even(tmp_path):
    out = tmp_path / "odd.mp4"
    result = enc.encode_frames(_frames(n=4, h=47, w=63), out, fps=10.0, size=(63, 47))
    assert result.fell_back is False
    assert result.padded is True
    info = probe_video(out)
    assert info.codec == "h264"
    assert (info.width, info.height) == (64, 48)


def test_encode_frames_bad_frame_shape_cleans_temp(tmp_path):
    out = tmp_path / "bad.mp4"

    def gen():
        yield np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(enc.EncodeError):
        enc.encode_frames(gen(), out, fps=10.0, size=(64, 48))
    assert not out.exists()


class _BrokenStdin:
    def write(self, data):
        raise BrokenPipeError("ffmpeg stdin closed")

    def flush(self):
        pass

    def close(self):
        pass


class _FakeProc:
    stdin = _BrokenStdin()

    def poll(self):
        return 1

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 1


def test_encode_frames_broken_pipe_cleans_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(enc, "_has_libx264", lambda: True)
    monkeypatch.setattr(enc.subprocess, "Popen", lambda *a, **k: _FakeProc())
    out = tmp_path / "broken.mp4"
    with pytest.raises(enc.EncodeError):
        enc.encode_frames(_frames(), out, fps=10.0, size=(64, 48))
    assert not out.exists()
