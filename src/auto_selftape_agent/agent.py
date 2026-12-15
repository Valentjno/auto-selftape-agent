"""Python Agent API: look-building and full job execution.

``run_job`` precedence:

- Settings: explicit ``settings`` object > ``settings_file`` >
  ``config/user_settings.yaml`` (repo-relative, when it exists) >
  packaged defaults (``config/default.yaml``, else code defaults).
- Look: explicit ``preset`` argument > prompt preset word >
  persistent ``settings.look`` > ``LookConfig`` defaults. An explicit
  ``intensity`` override is applied *after* the prompt (validated
  0..100, sets ``dramatic_intensity``). Prompt adjustments other than
  the preset word still apply on top of an explicit preset.
- Background: explicit ``background`` argument > the settings'
  ``background.default_asset`` resolved repo-relative (the pipeline
  generates the default studio asset when that file is missing).
"""

from pathlib import Path

from auto_selftape_agent.config import load_preset
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.lighting.prompt_parser import parse_prompt_with_warnings
from auto_selftape_agent.settings import Settings, load_settings

__all__ = ["build_look", "load_effective_settings", "run_job"]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_look(
    prompt: str | None = None,
    preset: str | None = None,
    base: LookConfig | None = None,
) -> LookConfig:
    """Resolve a validated ``LookConfig``.

    Precedence: explicit ``preset`` argument > a preset word inside
    ``prompt`` > ``base`` (used only when ``preset`` is None; ``run_job``
    passes the persistent ``settings.look`` here) > ``LookConfig``
    defaults. Other prompt adjustments always apply on top of the
    starting point — but when ``preset`` is given they cannot switch
    the preset away from it (``lock_preset`` in the parser).
    An unknown ``preset`` name propagates ``load_preset``'s
    ``FileNotFoundError``/``ValueError``.
    """
    if preset is not None:
        starting = load_preset(preset)
        locked = True
    elif base is not None:
        starting = base
        locked = False
    else:
        starting = LookConfig()
        locked = False

    if prompt is None:
        return LookConfig.model_validate(starting.model_dump())
    result, _warnings = parse_prompt_with_warnings(prompt, starting, lock_preset=locked)
    return result


def _resolve_settings(settings, settings_file):
    if settings is not None:
        return settings
    if settings_file is not None:
        return load_settings(Path(settings_file))
    user = _repo_root() / "config" / "user_settings.yaml"
    if user.is_file():
        return load_settings(user)
    packaged = _repo_root() / "config" / "default.yaml"
    if packaged.is_file():
        return load_settings(packaged)
    return Settings()


def load_effective_settings(settings_file=None) -> Settings:
    """Load effective settings exactly as ``run_job`` does without an
    explicit settings object: explicit ``settings_file`` >
    ``config/user_settings.yaml`` (when it exists) > packaged defaults.
    """
    return _resolve_settings(None, settings_file)


def _settings_look(settings) -> LookConfig:
    """Validated ``settings.look`` (defaults when absent/unusual)."""
    look = getattr(settings, "look", None)
    if look is None:
        return LookConfig()
    if isinstance(look, LookConfig):
        return LookConfig.model_validate(look.model_dump())
    if isinstance(look, dict):
        return LookConfig.model_validate(look)
    return LookConfig.model_validate(look.model_dump())


def _resolve_background(background, settings) -> Path:
    if background is not None:
        return Path(background)
    asset = ""
    try:
        asset = str(settings.background.default_asset or "")
    except Exception:
        asset = ""
    if not asset:
        asset = "assets/backgrounds/default_studio.png"
    p = Path(asset)
    if p.is_absolute():
        return p
    return _repo_root() / p


def run_job(
    input_path,
    output_path,
    prompt=None,
    preset=None,
    background=None,
    intensity=None,
    settings=None,
    settings_file=None,
    diagnostics=False,
    progress=False,
):
    """Run one full self-tape job and return its ``RunReport``.

    See the module docstring for the settings/look/background precedence.
    ``intensity`` must be within 0..100; out-of-range values raise
    ``ValueError`` before any file is written. This function never
    modifies the settings file.
    """
    from auto_selftape_agent.rendering.pipeline import run_pipeline

    resolved = _resolve_settings(settings, settings_file)

    # Look, capturing prompt-parser warnings. Precedence: explicit
    # preset arg > prompt preset word > settings.look > defaults.
    if preset is not None:
        starting = load_preset(preset)
        locked = True
    else:
        starting = _settings_look(resolved)
        locked = False
    if prompt is not None:
        look, warnings = parse_prompt_with_warnings(prompt, starting, lock_preset=locked)
    else:
        look = LookConfig.model_validate(starting.model_dump())
        warnings = []

    if intensity is not None:
        if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
            raise ValueError(f"intensity must be a number in 0..100, got {intensity!r}")
        if int(intensity) != intensity or not (0 <= int(intensity) <= 100):
            raise ValueError(f"intensity must be between 0 and 100, got {intensity!r}")
        look = look.model_copy(update={"dramatic_intensity": int(intensity)})
        look = LookConfig.model_validate(look.model_dump())

    bg = _resolve_background(background, resolved)
    return run_pipeline(
        Path(input_path),
        Path(output_path),
        resolved,
        look,
        bg,
        diagnostics=bool(diagnostics),
        progress=bool(progress),
        extra_warnings=warnings,
    )
