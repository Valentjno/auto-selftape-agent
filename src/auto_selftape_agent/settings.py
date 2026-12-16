"""Persistent user settings (`config/user_settings.yaml`).

The packaged example (`config/user_settings.example.yaml`, spec §5) is the
template users copy and edit. ``load_settings``/``save_settings`` validate
everything through Pydantic before it is used or written. Per-run CLI
overrides (added in later tasks) must never rewrite this file unless the
user explicitly runs a ``settings set`` command.
"""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from auto_selftape_agent.lighting.config import LookConfig


class AppSettings(BaseModel):
    name: str = "auto-selftape-agent"
    version: str = "0.1.0"


class ProcessingSettings(BaseModel):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["fp32", "fp16"] = "fp32"
    max_long_edge: int = Field(default=768, ge=1)
    batch_size: int = Field(default=1, ge=1)
    # Motion-adaptive EMA default: 0.85 measured -25% flicker variation with
    # far less moving-edge lag than plain EMA 0.7 (see temporal.stabilization).
    temporal_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    preserve_audio: bool = True
    preserve_original_subject: bool = True


# Short alias matching the pinned naming in the implementation plan.
Processing = ProcessingSettings


class BackgroundSettings(BaseModel):
    mode: Literal["image", "video"] = "image"
    default_asset: str = "assets/backgrounds/default_studio.png"
    fit: Literal["cover", "contain", "stretch"] = "cover"
    blur: float = Field(default=0.0, ge=0.0, le=1.0)


Background = BackgroundSettings


class ModelsSettings(BaseModel):
    primary_matting: str = "modnet"
    refinement: str = "none"
    tracking: str = "none"
    model_directory: str = "models"


class Settings(BaseModel):
    app: AppSettings = Field(default_factory=AppSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    background: BackgroundSettings = Field(default_factory=BackgroundSettings)
    look: LookConfig = Field(default_factory=LookConfig)
    models: ModelsSettings = Field(default_factory=ModelsSettings)


def load_settings(path: str | Path) -> Settings:
    """Load and validate settings from a YAML file.

    Raises ``FileNotFoundError`` if ``path`` does not exist and
    ``pydantic.ValidationError`` if the contents are invalid. An empty
    file yields the packaged defaults.
    """
    settings_path = Path(path)
    if not settings_path.is_file():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a mapping: {settings_path}")
    return Settings(**data)


def save_settings(settings: Settings, path: str | Path) -> None:
    """Write validated settings to ``path`` as YAML, creating parent dirs.

    The write is atomic: content goes to a sibling temp file first and is
    then moved over the target with :func:`os.replace`, so a failed or
    interrupted save never leaves a truncated settings file behind.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(settings.model_dump(mode="json"), sort_keys=False, allow_unicode=False)
    tmp_path = target.with_name(target.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
