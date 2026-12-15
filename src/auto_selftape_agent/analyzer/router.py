"""Deterministic matting-model router.

v0.1.0 ships exactly one matting model (MODNet), so the router's job is to
*record that decision deterministically*, not to be clever:

- If ``settings.models.primary_matting`` is set (non-empty), it is returned
  verbatim (normalised to lower-case), provided it names a supported model.
- Otherwise (no settings, no ``models`` section, empty value) the default
  ``"modnet"`` is returned.
- Any other name raises ``ValueError`` -- silently falling back to MODNet
  for an unknown/unverified model would hide configuration errors, and
  ViTMatte-S / SAM2 stay disabled until their checkpoints are verified
  (Task 3) and an adapter exists.

``video_info`` is accepted for signature stability (later versions may route
on resolution/fps) but does not influence the v0.1.0 choice.
"""

SUPPORTED_MATTING_MODELS = frozenset({"modnet"})
DEFAULT_MATTING_MODEL = "modnet"


def _requested_model(settings: object) -> str:
    if settings is None:
        return ""
    if isinstance(settings, dict):
        models = settings.get("models", settings)
        if isinstance(models, dict):
            return str(models.get("primary_matting", "") or "")
        return str(getattr(models, "primary_matting", "") or "")
    models = getattr(settings, "models", None)
    if models is None:
        primary = getattr(settings, "primary_matting", "")
        return str(primary or "")
    if isinstance(models, dict):
        return str(models.get("primary_matting", "") or "")
    return str(getattr(models, "primary_matting", "") or "")


def choose_matting_model(settings: object, video_info: object = None) -> str:
    """Return the matting model name for this run (see module docstring)."""
    del video_info  # v0.1.0: routing is settings-only, deliberately.
    requested = _requested_model(settings).strip().lower()
    if not requested:
        return DEFAULT_MATTING_MODEL
    if requested not in SUPPORTED_MATTING_MODELS:
        supported = ", ".join(sorted(SUPPORTED_MATTING_MODELS))
        raise ValueError(
            f"unknown/unsupported matting model {requested!r}: v0.1.0 supports "
            f"only {supported} (other models stay disabled until verified)"
        )
    return requested


__all__ = ["DEFAULT_MATTING_MODEL", "SUPPORTED_MATTING_MODELS", "choose_matting_model"]
