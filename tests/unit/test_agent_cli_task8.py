import hashlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from auto_selftape_agent import agent
from auto_selftape_agent.cli import app
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.rendering.pipeline import PipelineError, RunReport
from auto_selftape_agent.settings import Settings, load_settings, save_settings

runner = CliRunner()


def _fake_report(out: Path, look=None) -> RunReport:
    return RunReport(
        model="modnet",
        device="cpu",
        input_resolution=(96, 128),
        inference_long_edge=768,
        fps=10.0,
        duration_s=1.2,
        frames_processed=12,
        elapsed_s=0.5,
        fallbacks=[],
        warnings=[],
        errors=[],
        look=look if look is not None else LookConfig(),
        empty_mask_ratio=0.0,
        mask_variation=0.01,
    )


def _capture_run_job(monkeypatch):
    captured = {}

    def fake_pipeline(input_path, output_path, settings, look, background, **kw):
        captured["look"] = look
        captured["settings"] = settings
        captured["kw"] = kw
        return _fake_report(output_path, look=look)

    monkeypatch.setattr("auto_selftape_agent.rendering.pipeline.run_pipeline", fake_pipeline)
    return captured


def _settings_file_with_look(tmp_path, *, preset="cinematic", intensity=77):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        Settings(look=LookConfig(preset=preset, dramatic_intensity=intensity)), settings_path
    )
    return settings_path


def test_run_job_uses_persistent_settings_look(tmp_path, monkeypatch):
    captured = _capture_run_job(monkeypatch)
    settings_path = _settings_file_with_look(tmp_path)
    report = agent.run_job(tmp_path / "i.mp4", tmp_path / "o.mp4", settings_file=settings_path)
    assert report.look.preset == "cinematic"
    assert report.look.dramatic_intensity == 77
    assert captured["look"].preset == "cinematic"
    assert captured["look"].dramatic_intensity == 77


def test_run_job_prompt_preset_beats_settings_look(tmp_path, monkeypatch):
    _capture_run_job(monkeypatch)
    settings_path = _settings_file_with_look(tmp_path)
    report = agent.run_job(
        tmp_path / "i.mp4",
        tmp_path / "o.mp4",
        prompt="natural",
        settings_file=settings_path,
    )
    assert report.look.preset == "natural"


def test_run_job_explicit_preset_beats_settings_look(tmp_path, monkeypatch):
    _capture_run_job(monkeypatch)
    settings_path = _settings_file_with_look(tmp_path)
    report = agent.run_job(
        tmp_path / "i.mp4",
        tmp_path / "o.mp4",
        preset="dramatic",
        settings_file=settings_path,
    )
    assert report.look.preset == "dramatic"
    assert report.look.dramatic_intensity == 85


def test_run_job_explicit_preset_beats_prompt_preset(tmp_path, monkeypatch):
    _capture_run_job(monkeypatch)
    settings_path = _settings_file_with_look(tmp_path)
    report = agent.run_job(
        tmp_path / "i.mp4",
        tmp_path / "o.mp4",
        prompt="natural",
        preset="dramatic",
        settings_file=settings_path,
    )
    assert report.look.preset == "dramatic"


def test_run_job_settings_object_look_used(tmp_path, monkeypatch):
    _capture_run_job(monkeypatch)
    settings = Settings(look=LookConfig(preset="cinematic", dramatic_intensity=77))
    report = agent.run_job(tmp_path / "i.mp4", tmp_path / "o.mp4", settings=settings)
    assert report.look.preset == "cinematic"
    assert report.look.dramatic_intensity == 77


def test_run_job_intensity_out_of_range(tmp_path):
    with pytest.raises(ValueError, match="intensity"):
        agent.run_job(tmp_path / "i.mp4", tmp_path / "o.mp4", intensity=101, settings=Settings())


def test_run_job_intensity_override_after_prompt(tmp_path, monkeypatch):
    captured = {}

    def fake_pipeline(input_path, output_path, settings, look, background, **kw):
        captured["look"] = look
        captured["kw"] = kw
        return _fake_report(output_path)

    monkeypatch.setattr("auto_selftape_agent.rendering.pipeline.run_pipeline", fake_pipeline)
    # agent imports run_pipeline lazily/at call time via module attr lookup below
    report = agent.run_job(
        tmp_path / "i.mp4",
        tmp_path / "o.mp4",
        prompt="warm rim light from the right",
        preset="professional",
        intensity=35,
        settings=Settings(processing={"device": "cpu"}),
    )
    assert report.look.dramatic_intensity == 35
    assert captured["look"].light_direction == "right"
    assert captured["look"].color_temperature_kelvin < 5600


def test_cli_run_does_not_rewrite_settings_file(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.yaml"
    save_settings(Settings(), settings_path)
    before = hashlib.sha256(settings_path.read_bytes()).hexdigest()

    def fake_run_job(*args, **kwargs):
        return _fake_report(
            Path(kwargs.get("output_path") or (args[1] if len(args) > 1 else "o.mp4"))
        )

    monkeypatch.setattr(agent, "run_job", fake_run_job)
    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(tmp_path / "i.mp4"),
            "--output",
            str(tmp_path / "o.mp4"),
            "--settings-file",
            str(settings_path),
            "--preset",
            "cinematic",
            "--intensity",
            "35",
        ],
    )
    assert result.exit_code == 0, result.output
    after = hashlib.sha256(settings_path.read_bytes()).hexdigest()
    assert before == after
    assert "o.mp4" in result.output


def test_cli_run_pipeline_error_clean(tmp_path, monkeypatch):
    def fake_run_job(*a, **k):
        raise PipelineError("checkpoint missing; run: auto-selftape models download modnet")

    monkeypatch.setattr(agent, "run_job", fake_run_job)
    result = runner.invoke(app, ["run", "--input", "i.mp4", "--output", "o.mp4"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_cli_demo_missing_input_guidance(tmp_path):
    result = runner.invoke(app, ["demo", "--input", str(tmp_path / "missing.mp4")])
    assert result.exit_code == 1
    assert "pexels.com" in result.output.lower()
    assert "manual" in result.output.lower()


def test_cli_benchmark_smoke_synthetic(tmp_path, monkeypatch):
    def fake_run_job(*args, **kwargs):
        return _fake_report(Path("o.mp4"))

    monkeypatch.setattr(agent, "run_job", fake_run_job)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["benchmark", "--frames", "10"])
    assert result.exit_code == 0, result.output
    assert "modnet" in result.output
    assert "10" in result.output


def test_cli_run_unknown_preset_clean_error(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(tmp_path / "i.mp4"),
            "--output",
            str(tmp_path / "o.mp4"),
            "--preset",
            "doesnotexist",
        ],
    )
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_cli_run_missing_settings_file_clean_error(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(tmp_path / "i.mp4"),
            "--output",
            str(tmp_path / "o.mp4"),
            "--settings-file",
            str(tmp_path / "missing.yaml"),
        ],
    )
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_cli_run_malformed_settings_yaml_clean_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("processing: [unclosed\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(tmp_path / "i.mp4"),
            "--output",
            str(tmp_path / "o.mp4"),
            "--settings-file",
            str(bad),
        ],
    )
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_cli_run_input_equals_output_clean_error(tmp_path):
    same = tmp_path / "same.mp4"
    result = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(same),
            "--output",
            str(same),
            "--settings-file",
            str(_settings_file_with_look(tmp_path)),
        ],
    )
    assert result.exit_code == 1
    assert "input and output paths must differ" in result.output
    assert "Traceback" not in result.output


def test_temporal_default_is_085():
    assert Settings().processing.temporal_strength == pytest.approx(0.85)
    loaded = load_settings(
        Path(__file__).resolve().parents[2] / "config" / "user_settings.example.yaml"
    )
    assert loaded.processing.temporal_strength == pytest.approx(0.85)
