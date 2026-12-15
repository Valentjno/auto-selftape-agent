from typer.testing import CliRunner

from auto_selftape_agent.cli import app

runner = CliRunner()


def test_doctor_exits_zero_and_reports_hardware() -> None:
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    # Labels for every field the doctor report must surface. Values are
    # machine-dependent (GPU may be absent in CI), so assert labels/types,
    # not a specific GPU model.
    for label in ("Python", "PyTorch", "CUDA", "GPU", "VRAM", "ffmpeg", "ffprobe"):
        assert label in result.output


def test_help_lists_doctor() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "doctor" in result.output
