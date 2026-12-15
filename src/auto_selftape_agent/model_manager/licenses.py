"""Licence reporting for registry models."""

from pathlib import Path

from auto_selftape_agent.model_manager.registry import ModelInfo, get_model, list_models


def show_model_license(name: str, registry_path: str | Path | None = None) -> str:
    """Return a human-readable licence record for *name*.

    Raises :class:`~auto_selftape_agent.model_manager.registry.ModelNotFoundError`
    for unknown models.
    """
    info = get_model(name, registry_path)
    sha256 = info.checkpoint.sha256 or "unknown (unverified)"
    return (
        f"{info.name}: {info.license}\n"
        f"  role: {info.role}\n"
        f"  repo: {info.repo}\n"
        f"  source: {info.source}\n"
        f"  checkpoint: {info.checkpoint.filename} (sha256: {sha256})\n"
        f"  verified: {info.verified}\n"
        f"  enabled: {info.enabled}"
    )


def list_licenses(
    registry_path: str | Path | None = None,
) -> list[ModelInfo]:
    """Return every registry entry (for licence tables)."""
    return list_models(registry_path)
