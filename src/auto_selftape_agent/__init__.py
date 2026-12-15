"""auto-selftape-agent: local AI background replacement for self-tapes."""

from auto_selftape_agent.hardware import HardwareInfo, choose_device, probe_hardware
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.settings import Settings, load_settings, save_settings

__version__ = "0.1.0"

__all__ = [
    "HardwareInfo",
    "LookConfig",
    "Settings",
    "__version__",
    "choose_device",
    "load_settings",
    "probe_hardware",
    "save_settings",
]
