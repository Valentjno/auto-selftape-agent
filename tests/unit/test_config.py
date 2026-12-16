from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.settings import load_settings, save_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "config" / "user_settings.example.yaml"
PRESETS_DIR = REPO_ROOT / "config" / "presets"
REGISTRY = REPO_ROOT / "models" / "registry.yaml"
PLACEHOLDER = "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"


def _load_preset(name: str) -> LookConfig:
    data = yaml.safe_load((PRESETS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return LookConfig(**data)


def test_load_example_settings_verbatim() -> None:
    settings = load_settings(EXAMPLE)

    assert settings.app.name == "auto-selftape-agent"
    assert settings.app.version == "0.1.0"
    assert settings.processing.device == "auto"
    assert settings.processing.precision == "fp32"
    assert settings.processing.max_long_edge == 768
    assert settings.processing.batch_size == 1
    assert settings.processing.temporal_strength == 0.85
    assert settings.processing.preserve_audio is True
    assert settings.processing.preserve_original_subject is True
    assert settings.background.mode == "image"
    assert settings.background.default_asset == "assets/backgrounds/default_studio.png"
    assert settings.background.fit == "cover"
    assert settings.background.blur == 0.0
    assert settings.look.preset == "professional"
    assert settings.look.dramatic_intensity == 35
    assert settings.look.key_light_strength == 0.55
    assert settings.look.fill_light_strength == 0.30
    assert settings.look.rim_light_strength == 0.10
    assert settings.look.shadow_opacity == 0.25
    assert settings.look.spotlight_strength == 0.15
    assert settings.look.vignette_strength == 0.10
    assert settings.look.color_temperature_kelvin == 5600
    assert settings.models.primary_matting == "modnet"
    assert settings.models.refinement == "none"
    assert settings.models.tracking == "none"
    assert settings.models.model_directory == "models"


def test_look_config_defaults_match_pinned_interface() -> None:
    look = LookConfig()

    assert look.preset == "professional"
    assert look.dramatic_intensity == 35
    assert look.key_light_strength == 0.55
    assert look.fill_light_strength == 0.30
    assert look.rim_light_strength == 0.10
    assert look.shadow_opacity == 0.25
    assert look.shadow_blur == 12
    assert look.spotlight_strength == 0.15
    assert look.vignette_strength == 0.10
    assert look.color_temperature_kelvin == 5600
    assert look.light_direction == "left"
    assert look.background_blur == 0.0
    assert look.subject_color_match == 0.0


def test_look_config_rejects_out_of_range_values() -> None:
    with pytest.raises(ValidationError):
        LookConfig(dramatic_intensity=101)
    with pytest.raises(ValidationError):
        LookConfig(dramatic_intensity=-1)
    with pytest.raises(ValidationError):
        LookConfig(key_light_strength=1.5)
    with pytest.raises(ValidationError):
        LookConfig(shadow_blur=-1)
    with pytest.raises(ValidationError):
        LookConfig(light_direction="diagonal")  # type: ignore[arg-type]


def test_look_config_rejects_kelvin_and_shadow_blur_out_of_bounds() -> None:
    with pytest.raises(ValidationError):
        LookConfig(color_temperature_kelvin=0)
    with pytest.raises(ValidationError):
        LookConfig(color_temperature_kelvin=20000)
    with pytest.raises(ValidationError):
        LookConfig(color_temperature_kelvin=3199)
    with pytest.raises(ValidationError):
        LookConfig(color_temperature_kelvin=9001)
    with pytest.raises(ValidationError):
        LookConfig(shadow_blur=-1)
    with pytest.raises(ValidationError):
        LookConfig(shadow_blur=101)
    # Boundary values are accepted.
    assert LookConfig(color_temperature_kelvin=3200).color_temperature_kelvin == 3200
    assert LookConfig(color_temperature_kelvin=9000).color_temperature_kelvin == 9000
    assert LookConfig(shadow_blur=0).shadow_blur == 0
    assert LookConfig(shadow_blur=100).shadow_blur == 100


def test_presets_carry_pinned_values() -> None:
    professional = _load_preset("professional")
    assert professional.preset == "professional"
    assert professional.dramatic_intensity == 35
    assert professional.key_light_strength == 0.55

    natural = _load_preset("natural")
    assert natural.dramatic_intensity == 10
    assert natural.rim_light_strength == 0.05

    cinematic = _load_preset("cinematic")
    assert cinematic.dramatic_intensity == 60
    assert cinematic.key_light_strength == 0.65
    assert cinematic.rim_light_strength == 0.20
    assert cinematic.shadow_opacity == 0.35
    assert cinematic.vignette_strength == 0.20

    dramatic = _load_preset("dramatic")
    assert dramatic.dramatic_intensity == 85
    assert dramatic.key_light_strength == 0.80
    assert dramatic.shadow_opacity == 0.50
    assert dramatic.vignette_strength == 0.30

    audition = _load_preset("audition")
    assert audition.dramatic_intensity == 20
    # "bg stays clean": no background blur / vignette tricks.
    assert audition.background_blur == 0.0
    assert audition.vignette_strength == 0.0


def test_settings_save_load_round_trip(tmp_path: Path) -> None:
    original = load_settings(EXAMPLE)
    target = tmp_path / "user_settings.yaml"

    save_settings(original, target)
    assert load_settings(target) == original


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "does-not-exist.yaml")


def test_save_settings_is_atomic_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "user_settings.yaml"
    save_settings(load_settings(EXAMPLE), target)
    before = target.read_text(encoding="utf-8")

    def _boom(src, dst):  # noqa: ANN001, ANN202
        raise OSError("simulated replace failure")

    monkeypatch.setattr("auto_selftape_agent.settings.os.replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_settings(load_settings(EXAMPLE), target)

    # Original file untouched, temp file cleaned up.
    assert target.read_text(encoding="utf-8") == before
    assert not (tmp_path / "user_settings.yaml.tmp").exists()


def test_model_registry_modnet_verified_others_placeholder() -> None:
    # Task 3 verified MODNet's official source (real URL + SHA-256);
    # ViTMatte-S / SAM2 remain disabled placeholders.
    data = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in data["models"]}

    assert set(entries) == {"modnet", "vitmatte_s", "sam2_tiny"}

    modnet = entries["modnet"]
    assert modnet["enabled"] is True
    assert modnet["role"] == "primary_portrait_matting"
    assert modnet["repo"] == "https://github.com/ZHKKKe/MODNet"
    assert modnet["checkpoint"]["filename"] == "modnet_portrait.ckpt"
    assert modnet["checkpoint"]["url"].startswith("https://drive.google.com/")
    assert len(modnet["checkpoint"]["sha256"]) == 64
    int(modnet["checkpoint"]["sha256"], 16)
    assert modnet["license"] == "Apache-2.0"
    assert modnet["source"] == "https://github.com/ZHKKKe/MODNet"
    assert modnet["verified"] is True

    vitmatte = entries["vitmatte_s"]
    assert vitmatte["enabled"] is False
    assert vitmatte["role"] == "optional_matting_refinement"
    assert vitmatte["repo"] == "https://github.com/hustvl/ViTMatte"
    assert vitmatte["checkpoint"]["filename"] == "vitmatte_s.pth"
    assert vitmatte["checkpoint"]["url"] == PLACEHOLDER
    assert vitmatte["checkpoint"]["sha256"] is None
    assert vitmatte["license"] == "MIT"
    assert vitmatte["verified"] is False

    sam2 = entries["sam2_tiny"]
    assert sam2["enabled"] is False
    assert sam2["role"] == "optional_tracking"
    assert sam2["repo"] == "https://github.com/facebookresearch/sam2"
    assert sam2["checkpoint"]["filename"] == "sam2.1_hiera_tiny.pt"
    assert sam2["checkpoint"]["url"] == PLACEHOLDER
    assert sam2["checkpoint"]["sha256"] is None
    assert sam2["license"] == "Apache-2.0"
    assert sam2["verified"] is False
