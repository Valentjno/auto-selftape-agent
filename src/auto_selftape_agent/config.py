"""Configuration facade.

The canonical definitions live in ``settings`` (persistent user settings)
and ``lighting.config`` (``LookConfig``, the pinned lighting interface).
This module re-exports them so callers can import all configuration types
from one place without duplicating definitions.
"""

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

__all__ = [
    "AppSettings",
    "Background",
    "BackgroundSettings",
    "LookConfig",
    "ModelsSettings",
    "Processing",
    "ProcessingSettings",
    "Settings",
    "load_settings",
    "save_settings",
]
