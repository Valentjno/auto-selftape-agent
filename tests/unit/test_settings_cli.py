"""Task 7 settings CLI tests: show / set / reset with --settings-file."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from auto_selftape_agent.cli import app
from auto_selftape_agent.settings import Settings, load_settings, save_settings

runner = CliRunner()


def _show(path: Path):
    return runner.invoke(app, ["settings", "show", "--settings-file", str(path)])


def _parse_shown_yaml(output: str) -> dict:
    lines = [ln for ln in output.splitlines() if not ln.startswith("#")]
    return yaml.safe_load("\n".join(lines))


def test_settings_help_lists_show_set_reset():
    result = runner.invoke(app, ["settings", "--help"])
    assert result.exit_code == 0, result.output
    for name in ("show", "set", "reset"):
        assert name in result.output


def test_show_without_file_uses_packaged_defaults_with_source_note(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    result = _show(target)

    assert result.exit_code == 0, result.output
    assert "packaged" in result.output.lower()
    data = _parse_shown_yaml(result.output)
    assert data["look"]["preset"] == "professional"
    assert data["look"]["dramatic_intensity"] == 35
    assert data["processing"]["device"] == "auto"
    # show must not create the user file
    assert not target.exists()


def test_show_with_existing_file_notes_user_source_and_values(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    settings = Settings()
    settings.look.preset = "dramatic"
    settings.look.dramatic_intensity = 77
    save_settings(settings, target)

    result = _show(target)

    assert result.exit_code == 0, result.output
    assert str(target) in result.output
    assert "user" in result.output.lower()
    data = _parse_shown_yaml(result.output)
    assert data["look"]["preset"] == "dramatic"
    assert data["look"]["dramatic_intensity"] == 77


def test_set_persists_preset_and_creates_file_from_packaged_defaults(tmp_path: Path):
    target = tmp_path / "nested" / "user_settings.yaml"
    result = runner.invoke(
        app,
        ["settings", "set", "look.preset", "cinematic", "--settings-file", str(target)],
    )

    assert result.exit_code == 0, result.output
    assert "cinematic" in result.output
    assert target.is_file()
    loaded = load_settings(target)
    assert loaded.look.preset == "cinematic"
    # untouched fields come from packaged defaults
    assert loaded.processing.device == "auto"
    assert loaded.look.dramatic_intensity == 35


def test_set_parses_int_bool_and_strings(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    for key, value in (
        ("look.dramatic_intensity", "70"),
        ("processing.device", "cuda"),
        ("processing.preserve_audio", "false"),
        ("background.default_asset", "assets/backgrounds/custom.png"),
        ("background.mode", "video"),
        ("models.primary_matting", "modnet"),
        ("processing.max_long_edge", "640"),
    ):
        result = runner.invoke(app, ["settings", "set", key, value, "--settings-file", str(target)])
        assert result.exit_code == 0, f"{key}: {result.output}"

    loaded = load_settings(target)
    assert loaded.look.dramatic_intensity == 70
    assert loaded.processing.device == "cuda"
    assert loaded.processing.preserve_audio is False
    assert loaded.background.default_asset == "assets/backgrounds/custom.png"
    assert loaded.background.mode == "video"
    assert loaded.models.primary_matting == "modnet"
    assert loaded.processing.max_long_edge == 640


def test_set_then_show_round_trip(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    result = runner.invoke(
        app,
        ["settings", "set", "look.preset", "cinematic", "--settings-file", str(target)],
    )
    assert result.exit_code == 0, result.output

    shown = _show(target)
    assert shown.exit_code == 0, shown.output
    assert _parse_shown_yaml(shown.output)["look"]["preset"] == "cinematic"
    assert str(target) in shown.output


def test_set_unknown_key_errors_no_traceback_and_file_unchanged(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    save_settings(Settings(), target)
    before = target.read_text(encoding="utf-8")

    for bad_key in ("look.bogus", "bogus.key", "look.preset.extra", "unknown"):
        result = runner.invoke(
            app, ["settings", "set", bad_key, "1", "--settings-file", str(target)]
        )
        assert result.exit_code != 0, bad_key
        assert "Error" in result.output, result.output
        assert "Traceback" not in result.output
        assert target.read_text(encoding="utf-8") == before


def test_set_unknown_key_does_not_create_missing_file(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    result = runner.invoke(
        app, ["settings", "set", "look.bogus", "1", "--settings-file", str(target)]
    )
    assert result.exit_code != 0
    assert "Error" in result.output
    assert "Traceback" not in result.output
    assert not target.exists()


def test_set_invalid_value_errors_and_file_unchanged(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    save_settings(Settings(), target)
    before = target.read_text(encoding="utf-8")

    for key, value in (
        ("look.dramatic_intensity", "101"),
        ("look.dramatic_intensity", "-1"),
        ("processing.device", "gpu"),
        ("processing.max_long_edge", "not-a-number"),
    ):
        result = runner.invoke(app, ["settings", "set", key, value, "--settings-file", str(target)])
        assert result.exit_code != 0, (key, value, result.output)
        assert "Error" in result.output
        assert "Traceback" not in result.output
        assert target.read_text(encoding="utf-8") == before


def test_reset_restores_packaged_defaults(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    settings = Settings()
    settings.look.preset = "dramatic"
    settings.look.dramatic_intensity = 99
    settings.processing.device = "cpu"
    save_settings(settings, target)

    result = runner.invoke(app, ["settings", "reset", "--settings-file", str(target)])

    assert result.exit_code == 0, result.output
    assert "reset" in result.output.lower()
    loaded = load_settings(target)
    assert loaded.look.preset == "professional"
    assert loaded.look.dramatic_intensity == 35
    assert loaded.processing.device == "auto"


def test_reset_creates_file_when_missing(tmp_path: Path):
    target = tmp_path / "user_settings.yaml"
    result = runner.invoke(app, ["settings", "reset", "--settings-file", str(target)])

    assert result.exit_code == 0, result.output
    assert load_settings(target).look.preset == "professional"


def test_doctor_and_models_still_work():
    doctor = runner.invoke(app, ["doctor"])
    assert doctor.exit_code == 0, doctor.output
    models = runner.invoke(app, ["models", "list"])
    assert models.exit_code == 0, models.output
