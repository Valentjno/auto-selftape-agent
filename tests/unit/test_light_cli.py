"""Friendly `light` CLI tests: show/set over persistent settings.look."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from auto_selftape_agent.agent import build_look
from auto_selftape_agent.cli import app
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.settings import Settings, load_settings, save_settings

runner = CliRunner()


def _light(*args: str, settings_file: Path):
    return runner.invoke(app, ["light", *args, "--settings-file", str(settings_file)])


def test_light_help_lists_show_and_set() -> None:
    result = runner.invoke(app, ["light", "--help"])
    assert result.exit_code == 0, result.output
    assert "show" in result.output
    assert "set" in result.output


def test_light_show_prints_effective_look(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    settings = Settings()
    settings.look.preset = "cinematic"
    settings.look.light_direction = "right"
    settings.look.dramatic_intensity = 77
    save_settings(settings, target)

    result = _light("show", settings_file=target)

    assert result.exit_code == 0, result.output
    assert "cinematic" in result.output
    assert "right" in result.output
    assert "77" in result.output


def test_light_set_direction_center_alias_and_intensity(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    save_settings(Settings(), target)

    result = _light("set", "--direction", "center", "--intensity", "80", settings_file=target)

    assert result.exit_code == 0, result.output
    assert "frontal" in result.output
    loaded = load_settings(target)
    assert loaded.look.light_direction == "frontal"
    assert loaded.look.dramatic_intensity == 80


def test_light_set_preset_then_explicit_overrides(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    save_settings(Settings(), target)

    result = _light("set", "--preset", "cinematic", "--intensity", "85", settings_file=target)

    assert result.exit_code == 0, result.output
    loaded = load_settings(target)
    assert loaded.look.preset == "cinematic"
    assert loaded.look.dramatic_intensity == 85
    assert loaded.look.rim_light_strength == pytest.approx(0.20)  # from preset


def test_light_set_without_options_fails_without_creating_file(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"

    result = _light("set", settings_file=target)

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output
    assert not target.exists()


def test_light_set_invalid_intensity_leaves_file_unchanged(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    save_settings(Settings(), target)
    before = target.read_text(encoding="utf-8")

    result = _light("set", "--intensity", "101", settings_file=target)

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert target.read_text(encoding="utf-8") == before


def test_light_set_unknown_direction_fails_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "settings.yaml"
    save_settings(Settings(), target)
    before = target.read_text(encoding="utf-8")

    result = _light("set", "--direction", "diagonal", settings_file=target)

    assert result.exit_code == 1
    assert "unknown direction" in result.output
    assert target.read_text(encoding="utf-8") == before


def test_agent_prompt_central_dramatic_italian() -> None:
    # The human sentence an Italian user would actually type to an agent.
    look = build_look(prompt="luce centrale, molto drammatica, intensità 80")
    assert look.light_direction == "frontal"
    # "intensità drammatica" is an intensity descriptor, not a preset switch
    # (pinned parser rule from the spec prompt): base preset is unchanged,
    # the requested drama arrives via dramatic_intensity.
    assert look.preset == "professional"
    assert look.dramatic_intensity == 80
    # English equivalent: "center" is an alias for frontal.
    en = build_look(prompt="center light, very dramatic, intensity 85")
    assert en.light_direction == "frontal"
    assert en.dramatic_intensity == 85


def test_lookconfig_fields_are_documented() -> None:
    # Agents/humans introspecting the model should find guidance per field.
    for name, field in LookConfig.model_fields.items():
        assert field.description, f"LookConfig.{name} has no description"
