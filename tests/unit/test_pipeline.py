import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.rendering.pipeline import PipelineError, run_pipeline
from auto_selftape_agent.rendering.report import report_path_for
from auto_selftape_agent.settings import BackgroundSettings, ProcessingSettings, Settings
from auto_selftape_agent.video.probe import probe_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


def _make_clip(path: Path, *, audio: bool = True, frames: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dur = frames / 10.0
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size=96x128:rate=10:duration={dur}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
        cmd += [
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return path


def _bg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((64, 64, 3), (30, 60, 90), dtype=np.uint8)).save(path)
    return path


class FakeAdapter:
    name = "fake"

    def __init__(self, *, empty=False, oom_once=False):
        self.max_long_edge = 768
        self.empty = empty
        self.oom_once = oom_once
        self.calls = 0
        self.loaded_device = None
        self.predict_devices = []

    def load(self, checkpoint, device):
        self.loaded_device = device

    def predict_alpha(self, frame, device):
        self.predict_devices.append(device)
        idx = self.calls
        self.calls += 1
        if self.oom_once and idx == 0:
            raise RuntimeError("CUDA out of memory. Tried to allocate 100 MiB")
        h, w = frame.shape[:2]
        alpha = np.zeros((h, w), dtype=np.float32)
        if not self.empty:
            x = (idx * 3) % max(1, w - 32)
            alpha[32:80, x : x + 32] = 1.0
        return alpha


def _factory(adapter):
    return lambda settings, device: adapter


def _settings(tmp_path):
    return Settings(processing=ProcessingSettings(device="cpu", temporal_strength=0.7))


def test_pipeline_full_run_with_fake(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=True)
    bg = _bg(tmp_path / "bg.png")
    out = tmp_path / "out.mp4"
    adapter = FakeAdapter()
    report = run_pipeline(
        inp, out, _settings(tmp_path), LookConfig(), bg, adapter_factory=_factory(adapter)
    )
    assert out.is_file()
    info = probe_video(out)
    assert (info.width, info.height) == (96, 128)
    assert info.has_audio is True
    assert report.frames_processed == 12
    assert report.model == "modnet"
    assert report.device == "cpu"
    assert report.empty_mask_ratio < 0.5
    # consistent device string load vs predict
    assert adapter.loaded_device == "cpu"
    assert set(adapter.predict_devices) == {"cpu"}
    diag = tmp_path / "out_diagnostics"
    assert (diag / "original_frame_0.png").is_file()
    assert (diag / "refined_mask_0.png").is_file()
    assert (diag / "composite_frame_0.png").is_file()
    assert (diag / "before_after_0.png").is_file()
    # mid frame diagnostics exist too
    assert any(diag.glob("before_after_*.png")) and len(list(diag.glob("before_after_*.png"))) >= 2
    rep = Path(report_path_for(out))
    assert rep.is_file()
    data = json.loads(rep.read_text())
    for k in (
        "model",
        "device",
        "input_resolution",
        "inference_long_edge",
        "fps",
        "duration_s",
        "frames_processed",
        "elapsed_s",
        "fallbacks",
        "warnings",
        "errors",
        "look",
        "empty_mask_ratio",
        "mask_variation",
    ):
        assert k in data, k
    assert data["input_path"] and data["output_path"] and data["background_path"]


def test_pipeline_no_audio_warning(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    bg = _bg(tmp_path / "bg.png")
    out = tmp_path / "out.mp4"
    report = run_pipeline(
        inp, out, _settings(tmp_path), LookConfig(), bg, adapter_factory=_factory(FakeAdapter())
    )
    assert out.is_file()
    assert any("no audio" in w for w in report.warnings)


def test_pipeline_empty_mask_aborts(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    bg = _bg(tmp_path / "bg.png")
    out = tmp_path / "out.mp4"
    with pytest.raises(PipelineError) as ei:
        run_pipeline(
            inp,
            out,
            _settings(tmp_path),
            LookConfig(),
            bg,
            adapter_factory=_factory(FakeAdapter(empty=True)),
        )
    assert not out.exists()
    assert "report" in str(ei.value).lower()
    assert Path(report_path_for(out)).is_file()
    data = json.loads(Path(report_path_for(out)).read_text())
    assert data["empty_mask_ratio"] >= 0.5


def test_pipeline_oom_once_retries(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    bg = _bg(tmp_path / "bg.png")
    out = tmp_path / "out.mp4"
    adapter = FakeAdapter(oom_once=True)
    report = run_pipeline(
        inp, out, _settings(tmp_path), LookConfig(), bg, adapter_factory=_factory(adapter)
    )
    assert out.is_file()
    assert report.fallbacks
    assert adapter.max_long_edge == 384


def test_pipeline_generates_default_studio_when_missing(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    bg = tmp_path / "assets" / "default_studio.png"
    settings = Settings(
        processing=ProcessingSettings(device="cpu", temporal_strength=0.0),
        background=BackgroundSettings(default_asset=str(bg)),
    )
    out = tmp_path / "out.mp4"
    report = run_pipeline(
        inp, out, settings, LookConfig(), bg, adapter_factory=_factory(FakeAdapter())
    )
    assert bg.is_file()
    assert out.is_file()
    assert report.frames_processed == 12


def test_pipeline_missing_custom_background_raises(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    out = tmp_path / "out.mp4"
    with pytest.raises(PipelineError):
        run_pipeline(
            inp,
            out,
            _settings(tmp_path),
            LookConfig(),
            tmp_path / "nope.png",
            adapter_factory=_factory(FakeAdapter()),
        )
    assert not out.exists()


def test_pipeline_diagnostics_alpha_preview(tmp_path):
    inp = _make_clip(tmp_path / "in.mp4", audio=False)
    bg = _bg(tmp_path / "bg.png")
    out = tmp_path / "out.mp4"
    run_pipeline(
        inp,
        out,
        _settings(tmp_path),
        LookConfig(),
        bg,
        diagnostics=True,
        adapter_factory=_factory(FakeAdapter()),
    )
    assert (tmp_path / "out_diagnostics" / "alpha_preview.mp4").is_file()
