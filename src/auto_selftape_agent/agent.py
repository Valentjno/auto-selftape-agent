"""Python Agent API — look-building part (Task 7).

``build_look`` is the only public function for now: it resolves a
``LookConfig`` from an optional base, an optional preset name, and an
optional natural-language prompt, using the deterministic parser in
``lighting.prompt_parser``. Precedence: an explicit ``base`` wins over
the ``preset`` argument; a preset word inside ``prompt`` wins over
both (see ``docs/PROMPT_GUIDE.md``).

``run_job`` (full pipeline execution) is intentionally *not* defined
here yet — it lands with the Task 8 rendering pipeline, which is the
sequence dependency recorded in the implementation plan. Nothing is
stubbed in its place.
"""

from auto_selftape_agent.config import load_preset
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.lighting.prompt_parser import parse_prompt_with_warnings

__all__ = ["build_look"]


def build_look(
    prompt: str | None = None,
    preset: str | None = None,
    base: LookConfig | None = None,
) -> LookConfig:
    """Resolve a validated ``LookConfig``.

    Precedence: ``base`` (if given) else ``load_preset(preset)`` (if
    given) else ``LookConfig`` defaults; then, if ``prompt`` is given,
    the prompt is parsed on top — including a preset word inside the
    prompt, which overrides both ``base`` and the ``preset`` argument.
    An unknown ``preset`` name propagates ``load_preset``'s
    ``FileNotFoundError``/``ValueError``.
    """
    if base is not None:
        starting = base
    elif preset is not None:
        starting = load_preset(preset)
    else:
        starting = LookConfig()

    if prompt is None:
        return LookConfig.model_validate(starting.model_dump())
    result, _warnings = parse_prompt_with_warnings(prompt, starting)
    return result
