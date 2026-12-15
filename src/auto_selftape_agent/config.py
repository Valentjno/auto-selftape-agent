"""Configuration facade.

The canonical definitions live in ``settings`` (persistent user settings)
and ``lighting.config`` (``LookConfig``, the pinned lighting interface).
This module re-exports them so callers can import all configuration types
from one place without duplicating definitions.
"""

from pathlib import Path

import yaml

from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.settings import (
    AppSettings,
    Background,
    BackgroundSettings,
    ModelsSettings,
    Processing,
    ProcessingSettings,
    Settings,
    load_settings,
    save_settings,
)


def _default_presets_dir() -> Path:
    """``<repo>/config/presets`` resolved from this package's location.

    This file lives at ``src/auto_selftape_agent/config.py``, so the repo
    root (which holds ``config/presets/``) is two parents above the package
    directory's parent chain: ``parents[2]`` of this file.
    """
    return Path(__file__).resolve().parents[2] / "config" / "presets"


def load_preset(name: str, presets_dir: Path | None = None) -> LookConfig:
    """Load and validate ``config/presets/{name}.yaml`` as a ``LookConfig``.

    The returned config's ``preset`` field is set to ``name``. Unknown names
    raise ``FileNotFoundError`` (listing the available presets); names with
    path separators/traversal raise ``ValueError``; invalid YAML contents
    propagate the Pydantic ``ValidationError`` from ``LookConfig``.
    """
    if not name or "/" in name or "\\" in name or ".." in name or name != Path(name).name:
        raise ValueError(f"Invalid preset name: {name!r}")
    directory = Path(presets_dir) if presets_dir is not None else _default_presets_dir()
    path = directory / f"{name}.yaml"
    if not path.is_file():
        available = (
            ", ".join(sorted(p.stem for p in directory.glob("*.yaml")))
            if directory.is_dir()
            else "(preset directory missing)"
        )
        raise FileNotFoundError(f"Preset {name!r} not found: {path} (available: {available})")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Preset file must contain a mapping: {path}")
    data["preset"] = name
    return LookConfig(**data)


__all__ = [
    "AppSettings",
    "Background",
    "BackgroundSettings",
    "LookConfig",
    "ModelsSettings",
    "Processing",
    "ProcessingSettings",
    "Settings",
    "load_preset",
    "load_settings",
    "save_settings",
]
