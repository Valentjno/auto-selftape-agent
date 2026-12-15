import pytest

from auto_selftape_agent.model_manager import (
    ModelNotFoundError,
    list_models,
    show_model_license,
    verify_model,
)
from auto_selftape_agent.model_manager.registry import get_model, load_registry


def test_shipped_registry_parses():
    models = list_models()

    names = {m.name for m in models}
    assert names == {"modnet", "vitmatte_s", "sam2_tiny"}

    by_name = {m.name: m for m in models}
    modnet = by_name["modnet"]
    assert modnet.enabled is True
    assert modnet.role == "primary_portrait_matting"
    assert modnet.checkpoint.filename == "modnet_portrait.ckpt"
    assert modnet.license == "Apache-2.0"
    # MODNet is verified in Task 3: real URL + 64-hex sha256.
    assert modnet.verified is True
    assert modnet.checkpoint.url.startswith(("http://", "https://"))
    assert modnet.checkpoint.sha256 is not None
    assert len(modnet.checkpoint.sha256) == 64
    int(modnet.checkpoint.sha256, 16)  # must be hex

    # ViTMatte-S / SAM2 stay disabled placeholders and must still parse.
    for name in ("vitmatte_s", "sam2_tiny"):
        entry = by_name[name]
        assert entry.enabled is False
        assert entry.verified is False
        assert entry.checkpoint.sha256 is None


def test_get_model_unknown_raises():
    with pytest.raises(ModelNotFoundError):
        get_model("no_such_model")


def test_show_model_license_known_and_unknown():
    text = show_model_license("modnet")
    assert "modnet" in text
    assert "Apache-2.0" in text

    with pytest.raises(ModelNotFoundError):
        show_model_license("no_such_model")


def test_verify_model_missing_file(tmp_path):
    result = verify_model("modnet", models_dir=tmp_path)
    assert result.name == "modnet"
    assert result.present is False
    assert result.sha256_ok is None
    assert result.path == tmp_path / "modnet_portrait.ckpt"
    assert "download" in result.detail.lower()


def test_load_registry_missing_file_raises(tmp_path):
    with pytest.raises((FileNotFoundError, ModelNotFoundError)):
        load_registry(tmp_path / "does_not_exist.yaml")
