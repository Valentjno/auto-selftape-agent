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


def test_doctor_still_works():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
