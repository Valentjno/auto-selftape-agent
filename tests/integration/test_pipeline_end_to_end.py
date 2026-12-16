import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DEMO = (
    REPO / "examples" / "input" / "pexels-4994144-man-sitting-while-talking-hd_720_1280_25fps.mp4"
)
CKPT = REPO / "models" / "modnet_portrait.ckpt"

pytestmark = pytest.mark.skipif(
    not (DEMO.is_file() and CKPT.is_file() and shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="real MODNet checkpoint, Pexels demo clip and ffmpeg/ffprobe required",
)


def test_pipeline_end_to_end_real_modnet(tmp_path):
    from auto_selftape_agent.config import load_preset
    from auto_selftape_agent.rendering.pipeline import run_pipeline
    from auto_selftape_agent.rendering.report import report_path_for
    from auto_selftape_agent.settings import BackgroundSettings, Settings
    from auto_selftape_agent.video.probe import probe_video

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-t",
            "2",
            "-i",
            str(DEMO),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(clip),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inp = probe_video(clip)
    bg = tmp_path / "default_studio.png"
    settings = Settings(background=BackgroundSettings(default_asset=str(bg)))
    out = tmp_path / "result.mp4"
    report = run_pipeline(inp.path, out, settings, load_preset("cinematic"), bg, diagnostics=True)

    assert out.is_file()
    info = probe_video(out)
    assert info.codec == "h264"
    assert (info.width, info.height) == (inp.width, inp.height)
    assert info.fps == pytest.approx(inp.fps, abs=0.1)
    assert info.duration_s == pytest.approx(inp.duration_s, abs=0.15)
    if inp.has_audio:
        assert info.has_audio is True
    else:
        assert any("no audio" in w for w in report.warnings)
    assert report.model == "modnet"
    assert report.empty_mask_ratio < 0.5
    assert report.mask_variation >= 0.0
    data = json.loads(Path(report_path_for(out)).read_text(encoding="utf-8"))
    for key in (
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
        assert key in data
    assert (tmp_path / "result_diagnostics" / "before_after_0.png").is_file()
    # Mid-frame diagnostics are captured too (frame 0 + mid), preview included.
    diag = tmp_path / "result_diagnostics"
    assert len(list(diag.glob("composite_frame_*.png"))) >= 2
    assert len(list(diag.glob("refined_mask_*.png"))) >= 2
    assert (diag / "alpha_preview.mp4").is_file()
