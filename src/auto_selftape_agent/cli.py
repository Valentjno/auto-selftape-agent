"""`auto-selftape` CLI.

Task 1 ships only the real ``doctor`` command. Later tasks register their
commands here incrementally (``models``, ``run``, ``settings``, ...) by
adding functions decorated with ``@app.command()`` — no restructuring of
this module is needed for that.

``doctor`` is a diagnostic report: it prints whatever it found (including
``MISSING`` for absent ffmpeg/ffprobe) and **always exits 0**, so it can
be used in install scripts and CI smoke checks on GPU-less machines. A
non-zero exit is reserved for the probe itself crashing.
"""

import typer
from rich.console import Console
from rich.table import Table

from auto_selftape_agent.hardware import HardwareInfo, probe_hardware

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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
