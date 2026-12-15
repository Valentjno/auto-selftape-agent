"""`auto-selftape` CLI.

Task 1 ships the real ``doctor`` command; Task 3 adds the ``models``
sub-app (``list|download|verify|licenses``) on top, leaving ``doctor``
unchanged. Task 7 adds the ``settings`` sub-app
(``show|set|reset``) for the persistent user settings file. Later tasks
register further commands here incrementally.

``doctor`` is a diagnostic report: it prints whatever it found (including
``MISSING`` for absent ffmpeg/ffprobe) and **always exits 0**, so it can
be used in install scripts and CI smoke checks on GPU-less machines. A
non-zero exit is reserved for the probe itself crashing. The ``models``
and ``settings set`` commands exit non-zero (cleanly, no traceback) when
a download/verification/settings operation fails.
"""

from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table

from auto_selftape_agent.hardware import HardwareInfo, probe_hardware
from auto_selftape_agent.model_manager import (
    ChecksumMismatchError,
    ModelNotFoundError,
    ModelNotVerifiedError,
    download_model,
    get_model,
    list_models,
    show_model_license,
    verify_model,
)
from auto_selftape_agent.settings import Settings, load_settings, save_settings

app = typer.Typer(
    name="auto-selftape",
    help="Local AI background replacement and cinematic relighting for self-tapes.",
    no_args_is_help=True,
)


@app.callback()
def _root() -> None:
    """auto-selftape commands (callback forces subcommand mode)."""


def _found(found: bool) -> str:
    return "found" if found else "MISSING"


def _render_doctor(info: HardwareInfo, console: Console) -> None:
    table = Table(title="auto-selftape-agent doctor")
    table.add_column("Check")
    table.add_column("Value")
    table.add_row("Python", info.python_version)
    table.add_row("PyTorch", info.torch_version or "not installed")
    table.add_row("CUDA available", str(info.cuda_available))
    table.add_row("GPU", info.gpu_name or "none detected")
    table.add_row("VRAM", f"{info.vram_mb} MB" if info.vram_mb is not None else "none detected")
    table.add_row("ffmpeg", _found(info.ffmpeg))
    table.add_row("ffprobe", _found(info.ffprobe))
    table.add_row("CPU count", str(info.cpu_count))
    table.add_row("RAM", f"{info.ram_mb} MB" if info.ram_mb is not None else "unknown")
    console.print(table)


@app.command()
def doctor() -> None:
    """Print a hardware/environment report. Writes no files. Exits 0."""
    info = probe_hardware()
    _render_doctor(info, Console())


models_app = typer.Typer(
    name="models",
    help="Manage model checkpoints (registry-based; weights never in Git).",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")

_MODEL_ERRORS = (ModelNotFoundError, ModelNotVerifiedError, ChecksumMismatchError)


def _percent_progress(console: Console):
    last_percent = -1

    def _report(done: int, total: int | None) -> None:
        nonlocal last_percent
        if total:
            percent = int(done * 100 / total)
            if percent != last_percent:
                last_percent = percent
                console.print(f"Downloading... {percent}% ({done}/{total} bytes)", end="\r")
        elif done % (8 * 1024 * 1024) < 1024 * 1024:
            console.print(f"Downloading... {done} bytes received", end="\r")

    return _report


@models_app.command("list")
def models_list() -> None:
    """List models from models/registry.yaml."""
    table = Table(title="Registered models")
    table.add_column("Name")
    table.add_column("Enabled")
    table.add_column("Verified")
    table.add_column("Role")
    table.add_column("Checkpoint")
    table.add_column("License")
    for model in list_models():
        table.add_row(
            model.name,
            str(model.enabled),
            str(model.verified),
            model.role,
            model.checkpoint.filename,
            model.license,
        )
    Console().print(table)


@models_app.command("licenses")
def models_licenses() -> None:
    """Show each model's licence, verification status and source."""
    table = Table(title="Model licences")
    table.add_column("Name")
    table.add_column("License")
    table.add_column("Verified")
    table.add_column("Source")
    for model in list_models():
        table.add_row(model.name, model.license, str(model.verified), model.source)
    Console().print(table)


@models_app.command("verify")
def models_verify(name: str | None = typer.Argument(None)) -> None:
    """Verify checkpoint presence + SHA-256 (all models, or one NAME)."""
    console = Console()
    if name is None:
        results = [(model, verify_model(model.name)) for model in list_models()]
    else:
        try:
            results = [(get_model(name), verify_model(name))]
        except ModelNotFoundError as exc:
            console.print(f"Error: {exc}", style="red")
            raise typer.Exit(code=1) from exc

    table = Table(title="Model verification")
    table.add_column("Name")
    table.add_column("Present")
    table.add_column("SHA-256 OK")
    table.add_column("Detail")
    failed = False
    for model, result in results:
        table.add_row(
            result.name,
            str(result.present),
            "unknown" if result.sha256_ok is None else str(result.sha256_ok),
            result.detail,
        )
        if model.enabled and result.sha256_ok is not True:
            failed = True
    console.print(table)
    if failed:
        raise typer.Exit(code=1)


@models_app.command("download")
def models_download(
    name: str | None = typer.Argument(None),
) -> None:
    """Download checkpoint(s): NAME, or all enabled+verified models.

    Disabled or unverified models are refused with an error (exit 1).
    """
    console = Console()
    targets = (
        [name] if name is not None else [m.name for m in list_models() if m.enabled and m.verified]
    )
    if not targets:
        console.print("Error: no enabled+verified models to download.", style="red")
        raise typer.Exit(code=1)

    failed = False
    for target in targets:
        console.print(f"Downloading model '{target}'...")
        try:
            path = download_model(target, progress_callback=_percent_progress(console))
        except _MODEL_ERRORS as exc:
            console.print(f"Error downloading '{target}': {exc}", style="red")
            failed = True
            continue
        console.print(f"Installed '{target}' at {path}")
        licence = show_model_license(target)
        console.print(licence)
    if failed:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# settings sub-app (Task 7)
#
# Effective config = the user settings file (`config/user_settings.yaml`,
# or `--settings-file PATH`) when it exists, else the packaged
# `config/default.yaml`. `settings reset` overwrites the user file with
# that same packaged default — one source of truth for both fallback
# and reset. Note: unknown YAML keys *inside* a settings file are still
# silently ignored by Pydantic (Task 1 policy, unchanged here); only
# `settings set` validates its dotted key explicitly and errors.
# ---------------------------------------------------------------------------

settings_app = typer.Typer(
    name="settings",
    help="Show, change, or reset persistent user settings.",
    no_args_is_help=True,
)
app.add_typer(settings_app, name="settings")

_SETTINGS_FILE_HELP = "Path to the user settings YAML (default: config/user_settings.yaml)."


def _repo_root() -> Path:
    """Repo root resolved from this file's location (same style as
    ``config._default_presets_dir``: this file is ``src/auto_selftape_agent/cli.py``)."""
    return Path(__file__).resolve().parents[2]


def _packaged_settings_path() -> Path:
    return _repo_root() / "config" / "default.yaml"


def _user_settings_path(settings_file: Path | None) -> Path:
    if settings_file is not None:
        return Path(settings_file)
    return _repo_root() / "config" / "user_settings.yaml"


def _load_packaged_settings() -> Settings:
    path = _packaged_settings_path()
    if path.is_file():
        return load_settings(path)
    return Settings()


def _load_effective_settings(path: Path) -> tuple[Settings, str]:
    """Return ``(settings, source_label)`` for display/notes."""
    if path.is_file():
        return load_settings(path), f"user settings ({path})"
    return _load_packaged_settings(), f"packaged defaults ({_packaged_settings_path()})"


def _settings_fail(message: str) -> NoReturn:
    Console().print(f"Error: {message}", style="red")
    raise typer.Exit(code=1)


def _validate_settings_key(key: str) -> list[str]:
    """Walk ``key`` over the ``Settings`` model fields.

    Raises ``ValueError`` for empty components or any unknown segment —
    explicit path validation, unlike the silent-ignore policy for
    unknown YAML keys inside settings files.
    """
    parts = key.split(".")
    if not key or any(not part for part in parts):
        raise ValueError(f"unknown settings key {key!r}")
    model: type[BaseModel] = Settings
    for index, part in enumerate(parts):
        fields = model.model_fields
        if part not in fields:
            raise ValueError(
                f"unknown settings key {key!r} (no field {part!r} on {model.__name__})"
            )
        annotation = fields[part].annotation
        if index < len(parts) - 1:
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                model = annotation
            else:
                raise ValueError(f"unknown settings key {key!r} ({part!r} is not a settings group)")
    return parts


def _get_nested(data: dict, parts: list[str]) -> object:
    current: object = data
    for part in parts:
        current = current[part]  # type: ignore[index]
    return current


def _set_nested(data: dict, parts: list[str], value: object) -> None:
    current = data
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


@settings_app.command("show")
def settings_show(
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
) -> None:
    """Print the effective config as YAML, with a `# Source:` note line.

    Source is the user settings file when it exists, otherwise the
    packaged defaults in ``config/default.yaml``. Writes no files.
    """
    target = _user_settings_path(settings_file)
    try:
        effective, source_label = _load_effective_settings(target)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load settings from {target}: {exc}")
    typer.echo(f"# Source: {source_label}")
    typer.echo(yaml.safe_dump(effective.model_dump(mode="json"), sort_keys=False), nl=False)


@settings_app.command("set")
def settings_set(
    key: str = typer.Argument(..., help="Dotted Settings path, e.g. look.preset."),
    value: str = typer.Argument(..., help="New value (parsed as YAML: ints/bools/strings)."),
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
) -> None:
    """Set one dotted settings key and persist it to the user settings file.

    The file is created from the current effective config (packaged
    defaults when no user file exists yet). Unknown keys and invalid
    values exit 1 with a clean error and leave the file unchanged.
    """
    try:
        parts = _validate_settings_key(key)
    except ValueError as exc:
        _settings_fail(str(exc))
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError as exc:
        _settings_fail(f"invalid value for {key!r}: {exc}")

    target = _user_settings_path(settings_file)
    try:
        effective, _source = _load_effective_settings(target)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load settings from {target}: {exc}")

    data = effective.model_dump()
    _set_nested(data, parts, parsed)
    try:
        updated = Settings(**data)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        detail = first.get("msg", str(exc))
        _settings_fail(f"invalid value for {key!r}: {detail}")

    save_settings(updated, target)
    resulting = _get_nested(updated.model_dump(mode="json"), parts)
    typer.echo(f"Set {key} to {resulting}")


@settings_app.command("reset")
def settings_reset(
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
) -> None:
    """Overwrite the user settings file with the packaged defaults.

    The packaged source is ``config/default.yaml`` — the same fallback
    ``settings show`` uses when no user file exists. Non-interactive.
    """
    target = _user_settings_path(settings_file)
    try:
        packaged = _load_packaged_settings()
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load packaged defaults: {exc}")
    save_settings(packaged, target)
    typer.echo(
        f"Settings reset to packaged defaults ({_packaged_settings_path()}). Written to {target}."
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
