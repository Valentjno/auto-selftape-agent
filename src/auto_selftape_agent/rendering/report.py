"""Run-report JSON serialization (single home for the report path rule)."""

import dataclasses
import json
from pathlib import Path

PIPELINE_VERSION = "0.1.0"


def report_path_for(output: Path) -> Path:
    """Report path for an output video: ``<output>.report.json`` sibling."""
    output = Path(output)
    return output.with_suffix(output.suffix + ".report.json")


def _jsonable(value: object) -> object:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))  # type: ignore[attr-defined]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_report(report: object, path: Path) -> Path:
    """Write ``report`` (a RunReport dataclass) as JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = _jsonable(dataclasses.asdict(report)) if dataclasses.is_dataclass(report) else {}
    if not isinstance(data, dict):
        data = {}
    data["pipeline_version"] = PIPELINE_VERSION
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
