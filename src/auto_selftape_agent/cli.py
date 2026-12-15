"""`auto-selftape` CLI.

Task 1 ships the real ``doctor`` command; Task 3 adds the ``models``
sub-app (``list|download|verify|licenses``) on top, leaving ``doctor``
unchanged. Later tasks register further commands here incrementally.

``doctor`` is a diagnostic report: it prints whatever it found (including
``MISSING`` for absent ffmpeg/ffprobe) and **always exits 0**, so it can
be used in install scripts and CI smoke checks on GPU-less machines. A
non-zero exit is reserved for the probe itself crashing. The ``models``
commands, by contrast, exit non-zero when a download/verification fails.
"""

import typer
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
