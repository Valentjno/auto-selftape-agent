from typer.testing import CliRunner

from auto_selftape_agent.cli import app

runner = CliRunner()


def test_models_help_lists_subcommands():
    result = runner.invoke(app, ["models", "--help"])
    assert result.exit_code == 0, result.output
    for cmd in ("list", "download", "verify", "licenses"):
        assert cmd in result.output


def test_models_list_shows_registry():
    result = runner.invoke(app, ["models", "list"])
    assert result.exit_code == 0, result.output
    assert "modnet" in result.output
    assert "vitmatte_s" in result.output
    assert "sam2_tiny" in result.output


def test_models_licenses_shows_licences():
    result = runner.invoke(app, ["models", "licenses"])
    assert result.exit_code == 0, result.output
    assert "Apache-2.0" in result.output
    assert "modnet" in result.output


def test_models_verify_unknown_fails():
    result = runner.invoke(app, ["models", "verify", "no_such_model_xyz"])
    assert result.exit_code != 0
    assert "no_such_model_xyz" in result.output or "not found" in result.output.lower()


def test_models_download_placeholder_refused(tmp_path, monkeypatch):
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "models:\n"
        "  - name: vitmatte_s\n"
        "    enabled: false\n"
        "    role: optional_matting_refinement\n"
        "    repo: https://example.invalid/repo\n"
        "    checkpoint:\n"
        "      filename: vitmatte_s.pth\n"
        '      url: "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"\n'
        "      sha256: null\n"
        "    license: MIT\n"
        "    source: https://example.invalid/repo\n"
        "    verified: false\n"
    )
    monkeypatch.setenv("AUTO_SELFTAPE_REGISTRY", str(registry))

    result = runner.invoke(app, ["models", "download", "vitmatte_s"])

    assert result.exit_code != 0
    assert not (tmp_path / "vitmatte_s.pth").exists()
    assert not (tmp_path / "vitmatte_s.pth.part").exists()


def _settings_file_with_models_dir(tmp_path, models_dir):
    from auto_selftape_agent.settings import ModelsSettings, Settings, save_settings

    path = tmp_path / "settings.yaml"
    save_settings(Settings(models=ModelsSettings(model_directory=str(models_dir))), path)
    return path


def test_models_verify_honours_settings_model_directory(tmp_path):
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    settings_path = _settings_file_with_models_dir(tmp_path, empty_dir)
    result = runner.invoke(
        app,
        ["models", "verify", "modnet", "--settings-file", str(settings_path)],
        env={"COLUMNS": "250"},
    )
    assert result.exit_code == 1, result.output  # enabled model, checkpoint missing there
    # Detail column shows the (empty) configured dir, not repo models/.
    assert str(empty_dir) in result.output
    assert "modnet_portrait.ckpt" in result.output


def test_models_download_honours_settings_model_directory(tmp_path, monkeypatch):
    import auto_selftape_agent.cli as cli_mod

    empty_dir = tmp_path / "dl_models"
    settings_path = _settings_file_with_models_dir(tmp_path, empty_dir)
    captured = {}

    def fake_download(name, **kwargs):
        captured["name"] = name
        captured["kwargs"] = kwargs
        return empty_dir / "modnet_portrait.ckpt"

    monkeypatch.setattr(cli_mod, "download_model", fake_download)
    result = runner.invoke(
        app,
        ["models", "download", "modnet", "--settings-file", str(settings_path)],
    )
    assert result.exit_code == 0, result.output
    assert captured["name"] == "modnet"
    assert captured["kwargs"].get("models_dir") is not None
    assert str(captured["kwargs"]["models_dir"]) == str(empty_dir)


def test_models_list_and_licenses_accept_settings_file(tmp_path):
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    settings_path = _settings_file_with_models_dir(tmp_path, empty_dir)
    for sub in ("list", "licenses"):
        result = runner.invoke(app, ["models", sub, "--settings-file", str(settings_path)])
        assert result.exit_code == 0, (sub, result.output)
        assert "modnet" in result.output


def test_doctor_still_works():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
