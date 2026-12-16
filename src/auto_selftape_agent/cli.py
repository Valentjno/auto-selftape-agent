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

import os
import shutil
import subprocess
import time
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

_MODELS_SETTINGS_HELP = "Path to the settings YAML (default: config/user_settings.yaml)."


def _models_dir_for_cli(settings_file: Path | None) -> Path | None:
    """Effective ``models.model_directory`` for the models commands.

    Same resolution as ``agent.run_job`` (explicit ``--settings-file`` >
    ``config/user_settings.yaml`` when it exists > packaged defaults),
    with one preservation rule: when neither an explicit file nor a user
    settings file supplies a directory, return ``None`` so the model
    manager's own resolution (``AUTO_SELFTAPE_MODELS_DIR`` env var >
    registry directory) applies unchanged. Relative directories are
    resolved repo-relative, matching the pipeline. A bad explicit/user
    settings file exits 1 cleanly (no traceback).
    """
    try:
        if settings_file is not None:
            effective = load_settings(Path(settings_file))
        elif os.environ.get("AUTO_SELFTAPE_MODELS_DIR"):
            return None
        else:
            user = _repo_root() / "config" / "user_settings.yaml"
            if not user.is_file():
                return None
            effective = load_settings(user)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load settings: {exc}")
    directory = str(effective.models.model_directory or "models")
    path = Path(directory)
    return path if path.is_absolute() else _repo_root() / path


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
def models_list(
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_MODELS_SETTINGS_HELP)
    ] = None,
) -> None:
    """List models from models/registry.yaml."""
    # Resolved (and validated) for consistency with run_job/models
    # download+verify; the registry listing itself is directory-independent.
    _ = _models_dir_for_cli(settings_file)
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
def models_licenses(
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_MODELS_SETTINGS_HELP)
    ] = None,
) -> None:
    """Show each model's licence, verification status and source."""
    _ = _models_dir_for_cli(settings_file)
    table = Table(title="Model licences")
    table.add_column("Name")
    table.add_column("License")
    table.add_column("Verified")
    table.add_column("Source")
    for model in list_models():
        table.add_row(model.name, model.license, str(model.verified), model.source)
    Console().print(table)


@models_app.command("verify")
def models_verify(
    name: str | None = typer.Argument(None),
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_MODELS_SETTINGS_HELP)
    ] = None,
) -> None:
    """Verify checkpoint presence + SHA-256 (all models, or one NAME)."""
    console = Console()
    models_dir = _models_dir_for_cli(settings_file)
    if name is None:
        results = [
            (model, verify_model(model.name, models_dir=models_dir)) for model in list_models()
        ]
    else:
        try:
            results = [(get_model(name), verify_model(name, models_dir=models_dir))]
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
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_MODELS_SETTINGS_HELP)
    ] = None,
) -> None:
    """Download checkpoint(s): NAME, or all enabled+verified models.

    Disabled or unverified models are refused with an error (exit 1).
    """
    console = Console()
    models_dir = _models_dir_for_cli(settings_file)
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
            path = download_model(
                target, models_dir=models_dir, progress_callback=_percent_progress(console)
            )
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

    try:
        save_settings(updated, target)
    except OSError as exc:
        _settings_fail(f"could not save settings to {target}: {exc}")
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
    try:
        save_settings(packaged, target)
    except OSError as exc:
        _settings_fail(f"could not save settings to {target}: {exc}")
    typer.echo(
        f"Settings reset to packaged defaults ({_packaged_settings_path()}). Written to {target}."
    )


# ---------------------------------------------------------------------------
# light: friendly front-end over settings.look (no dotted keys needed)
# ---------------------------------------------------------------------------

light_app = typer.Typer(
    help="Show or change the persistent lighting look (settings.look). "
    "For one-off runs use `run --preset/--intensity/--prompt` instead."
)
app.add_typer(light_app, name="light")

_DIRECTION_ALIASES = {
    "center": "frontal",
    "centre": "frontal",
    "central": "frontal",
    "centro": "frontal",
    "centrale": "frontal",
}
_LIGHT_FIELDS = (
    "preset",
    "dramatic_intensity",
    "light_direction",
    "key_light_strength",
    "fill_light_strength",
    "rim_light_strength",
    "shadow_opacity",
    "shadow_blur",
    "spotlight_strength",
    "vignette_strength",
    "color_temperature_kelvin",
    "background_blur",
    "subject_color_match",
)


@light_app.command("show")
def light_show(
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
) -> None:
    """Print the effective lighting look (persistent settings). Read-only."""
    target = _user_settings_path(settings_file)
    try:
        effective, source_label = _load_effective_settings(target)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load settings from {target}: {exc}")
    look = effective.look
    table = Table(title=f"Lighting look — {source_label}")
    table.add_column("Field")
    table.add_column("Value")
    for field in _LIGHT_FIELDS:
        table.add_row(field, str(getattr(look, field)))
    Console().print(table)


@light_app.command("set")
def light_set(
    direction: Annotated[
        str | None,
        typer.Option(
            "--direction",
            help="Key-light side: left | right | frontal (alias: center) | high.",
        ),
    ] = None,
    intensity: Annotated[
        int | None, typer.Option("--intensity", help="Dramatic intensity 0-100.")
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Base preset (natural/professional/cinematic/dramatic/audition); "
            "explicit --direction/--intensity/--kelvin apply on top.",
        ),
    ] = None,
    kelvin: Annotated[
        int | None, typer.Option("--kelvin", help="Colour temperature 3200-9000 (5600 = neutral).")
    ] = None,
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
) -> None:
    """Update persistent lighting settings and validate before saving.

    Examples: ``light set --direction center`` (frontal),
    ``light set --preset dramatic --intensity 85``. Invalid values exit 1
    with a clean error and leave the settings file unchanged.
    """
    if direction is None and intensity is None and preset is None and kelvin is None:
        _settings_fail("nothing to set: pass --direction, --intensity, --preset and/or --kelvin")
    target = _user_settings_path(settings_file)
    try:
        effective, _source = _load_effective_settings(target)
    except (ValidationError, ValueError, yaml.YAMLError, OSError) as exc:
        _settings_fail(f"could not load settings from {target}: {exc}")

    data = effective.model_dump()
    look = data["look"]
    if preset is not None:
        from auto_selftape_agent.config import load_preset

        try:
            look = load_preset(preset).model_dump()
        except OSError as exc:
            _settings_fail(str(exc))
    if direction is not None:
        canonical = _DIRECTION_ALIASES.get(direction.strip().lower(), direction.strip().lower())
        if canonical not in {"left", "right", "frontal", "high"}:
            _settings_fail(
                f"unknown direction {direction!r}; expected left, right, "
                "frontal (alias: center) or high"
            )
        look["light_direction"] = canonical
    if intensity is not None:
        look["dramatic_intensity"] = intensity
    if kelvin is not None:
        look["color_temperature_kelvin"] = kelvin
    data["look"] = look

    try:
        updated = Settings(**data)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        detail = first.get("msg", str(exc))
        _settings_fail(f"invalid light value: {detail}")
    try:
        save_settings(updated, target)
    except OSError as exc:
        _settings_fail(f"could not save settings to {target}: {exc}")
    typer.echo(
        f"Light updated: preset={updated.look.preset} "
        f"direction={updated.look.light_direction} "
        f"intensity={updated.look.dramatic_intensity} "
        f"kelvin={updated.look.color_temperature_kelvin} (written to {target})"
    )


# ---------------------------------------------------------------------------
# run / demo / benchmark (Task 8)
# ---------------------------------------------------------------------------


def _cli_fail(message: str) -> NoReturn:
    Console().print(f"Error: {message}", style="red")
    raise typer.Exit(code=1)


@app.command()
def run(
    input_path: Annotated[Path, typer.Option("--input", help="Input video (required).")],
    output_path: Annotated[Path, typer.Option("--output", help="Output video (required).")],
    background: Annotated[
        Path | None, typer.Option("--background", help="Background image/video.")
    ] = None,
    preset: Annotated[str | None, typer.Option("--preset", help="Look preset name.")] = None,
    intensity: Annotated[
        int | None, typer.Option("--intensity", help="Dramatic intensity 0-100.")
    ] = None,
    prompt: Annotated[
        str | None, typer.Option("--prompt", help="Natural-language look description.")
    ] = None,
    settings_file: Annotated[
        Path | None, typer.Option("--settings-file", help=_SETTINGS_FILE_HELP)
    ] = None,
    diagnostics: Annotated[
        bool, typer.Option("--diagnostics", help="Write diagnostics + alpha preview.")
    ] = False,
) -> None:
    """Process one video. Per-run overrides never modify the settings file."""
    from auto_selftape_agent import agent as _agent
    from auto_selftape_agent.rendering.pipeline import PipelineError as _PipelineError
    from auto_selftape_agent.rendering.report import report_path_for as _report_path_for

    try:
        report = _agent.run_job(
            input_path,
            output_path,
            prompt=prompt,
            preset=preset,
            background=background,
            intensity=intensity,
            settings_file=settings_file,
            diagnostics=diagnostics,
            progress=True,
        )
    except (_PipelineError, ValueError, OSError, yaml.YAMLError) as exc:
        _cli_fail(str(exc))
    console = Console()
    console.print(f"Output: {output_path}")
    console.print(f"Report: {_report_path_for(output_path)}")
    console.print(f"Device: {report.device}  Model: {report.model}")
    for warning in report.warnings:
        console.print(f"Warning: {warning}", style="yellow")


def _load_demo_config() -> dict:
    path = _repo_root() / "examples" / "demo.yaml"
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _resolve_repo_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else _repo_root() / p


_DEMO_INPUT_GUIDANCE = (
    "Demo input video not found.\n"
    "Download it manually from the official Pexels page:\n"
    "  https://www.pexels.com/video/video-of-a-man-talking-7415952/\n"
    "Licence: https://www.pexels.com/license/\n"
    "Download manually, then place the file in examples/input/ "
    "(expected name: pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4), "
    "and re-run: auto-selftape demo"
)


@app.command()
def demo(
    input_path: Annotated[Path | None, typer.Option("--input", help="Demo input video.")] = None,
) -> None:
    """Run the bundled demo workflow and stage outputs under outputs/demo/."""
    from auto_selftape_agent import agent as _agent
    from auto_selftape_agent.rendering.pipeline import PipelineError as _PipelineError
    from auto_selftape_agent.rendering.report import report_path_for as _report_path_for

    cfg = _load_demo_config()
    raw_input = input_path or cfg.get(
        "input", "examples/input/pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4"
    )
    inp = (
        raw_input
        if isinstance(raw_input, Path) and raw_input.is_absolute()
        else _resolve_repo_path(raw_input)
    )  # type: ignore[arg-type]
    if not inp.is_file():
        Console().print(f"Error: {_DEMO_INPUT_GUIDANCE}", style="red")
        raise typer.Exit(code=1)
    out = _resolve_repo_path(cfg.get("output", "outputs/demo/result.mp4"))
    preset = cfg.get("preset", "cinematic")
    try:
        _agent.run_job(inp, out, preset=str(preset), diagnostics=True)
    except (_PipelineError, ValueError, OSError, yaml.YAMLError) as exc:
        _cli_fail(str(exc))

    stage = out.parent
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inp, stage / "original.mp4")
    diag_dir = stage / f"{out.stem}_diagnostics"
    ba_files = sorted(diag_dir.glob("before_after_*.png")) if diag_dir.is_dir() else []
    if ba_files:
        shutil.copyfile(ba_files[len(ba_files) // 2], stage / "before_after.png")
    preview = diag_dir / "alpha_preview.mp4"
    if preview.is_file():
        shutil.copyfile(preview, stage / "alpha_preview.mp4")
    report_src = _report_path_for(out)
    if report_src.is_file():
        shutil.copyfile(report_src, stage / "report.json")
    if diag_dir.is_dir():
        dest = stage / "diagnostics"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(diag_dir, dest)
    console = Console()
    console.print(f"Demo output: {out}")
    console.print(f"Before/after: {stage / 'before_after.png'}")
    console.print(f"Report: {stage / 'report.json'}")


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        _cli_fail("ffmpeg not found on PATH; install ffmpeg and retry")
    return exe  # type: ignore[return-value]


def _trim_clip(src: Path, dst: Path, frames: int) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_bin(),
        "-y",
        "-i",
        str(src),
        "-frames:v",
        str(int(frames)),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Retry without audio copy (e.g. audio ended earlier than video).
        cmd2 = [
            _ffmpeg_bin(),
            "-y",
            "-i",
            str(src),
            "-frames:v",
            str(int(frames)),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ]
        proc2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
        if proc2.returncode != 0:
            _cli_fail(f"ffmpeg failed to trim clip: {(proc2.stderr or proc.stderr)[-1000:]}")
    return dst


def _make_synthetic_clip(dst: Path, frames: int) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.4, int(frames) / 25.0)
    cmd = [
        _ffmpeg_bin(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x240:rate=25:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        _cli_fail(f"ffmpeg failed to create synthetic clip: {(proc.stderr or '')[-1000:]}")
    return dst


@app.command()
def benchmark(
    input_path: Annotated[
        Path | None, typer.Option("--input", help="Input video to benchmark.")
    ] = None,
    frames: Annotated[int, typer.Option("--frames", help="Frames to process.")] = 60,
) -> None:
    """Benchmark the pipeline on a trimmed clip; print honest measured numbers."""
    from auto_selftape_agent import agent as _agent
    from auto_selftape_agent.rendering.pipeline import PipelineError as _PipelineError

    work = Path("outputs") / "benchmark"
    work.mkdir(parents=True, exist_ok=True)
    cfg = _load_demo_config()
    demo_inp = _resolve_repo_path(
        cfg.get("input", "examples/input/pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4")
    )
    if input_path is not None:
        src = Path(input_path)
        if not src.is_file():
            _cli_fail(f"input video not found: {src}")
        clip = _trim_clip(src, work / "clip.mp4", frames)
    elif demo_inp.is_file():
        clip = _trim_clip(demo_inp, work / "clip.mp4", frames)
    else:
        clip = _make_synthetic_clip(work / "synthetic.mp4", frames)
    out = work / "benchmark_out.mp4"
    start = time.perf_counter()
    try:
        report = _agent.run_job(clip, out, diagnostics=False)
    except (_PipelineError, ValueError, OSError, yaml.YAMLError) as exc:
        _cli_fail(str(exc))
    elapsed = time.perf_counter() - start
    processed_fps = report.frames_processed / elapsed if elapsed > 0 else 0.0
    table = Table(title="Benchmark (measured)")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Frames", str(report.frames_processed))
    table.add_row("Elapsed (s)", f"{elapsed:.2f}")
    table.add_row("Processed FPS", f"{processed_fps:.2f}")
    table.add_row("Device", str(report.device))
    table.add_row("Model", str(report.model))
    table.add_row("Mask variation", f"{report.mask_variation:.6f}")
    table.add_row("Empty-mask ratio", f"{report.empty_mask_ratio:.3f}")
    Console().print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
