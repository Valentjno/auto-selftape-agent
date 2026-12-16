"""Model registry: parsing ``models/registry.yaml`` and verification.

The registry YAML is the source of truth for known models (download URL,
expected SHA-256, licence, enabled/verified flags). Its shipped schema is::

    models:
      - name: modnet
        enabled: true
        role: primary_portrait_matting
        repo: https://github.com/ZHKKKe/MODNet
        checkpoint:
          filename: modnet_portrait.ckpt
          url: "https://..."          # or the placeholder below
          sha256: null                # or a 64-hex digest
        license: Apache-2.0
        source: https://github.com/ZHKKKe/MODNet
        verified: false

Until a model's official source is verified (Task 3 for MODNet), its
``url`` is the literal placeholder :data:`PLACEHOLDER_URL`, ``sha256`` is
null and ``verified`` is false; downloads for such entries are refused.

Path resolution: the registry defaults to ``<repo>/models/registry.yaml``
(found by walking up from this file, so both the ``src/`` layout and an
installed package work), overridable with the ``AUTO_SELFTAPE_REGISTRY``
environment variable or the ``registry_path`` argument. The models
directory (where checkpoints are downloaded to) defaults to the
registry's directory, overridable with ``AUTO_SELFTAPE_MODELS_DIR`` or
the ``models_dir`` argument.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from auto_selftape_agent.model_manager.checksum import sha256_file

PLACEHOLDER_URL = "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"

REGISTRY_ENV_VAR = "AUTO_SELFTAPE_REGISTRY"
MODELS_DIR_ENV_VAR = "AUTO_SELFTAPE_MODELS_DIR"


class ModelNotFoundError(LookupError):
    """Raised when a model name is not present in the registry."""


class ModelNotVerifiedError(RuntimeError):
    """Raised when a download is refused for an unverified/disabled model.

    Covers placeholder/null URLs, missing SHA-256, ``verified: false``
    entries, and disabled entries. No file is created in these cases.
    """


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file's SHA-256 differs from the registry."""

    def __init__(self, name: str, expected: str, actual: str) -> None:
        self.name = name
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"SHA-256 mismatch for model '{name}': expected {expected}, got {actual}; "
            "downloaded file was discarded"
        )


@dataclass(frozen=True)
class CheckpointInfo:
    filename: str
    url: str | None
    sha256: str | None


@dataclass(frozen=True)
class ModelInfo:
    name: str
    enabled: bool
    role: str
    repo: str
    checkpoint: CheckpointInfo
    license: str
    source: str
    verified: bool

    @property
    def license_source(self) -> str:
        """Alias matching the registry's licence/source provenance field."""
        return self.source


@dataclass(frozen=True)
class VerifyResult:
    name: str
    present: bool
    sha256_ok: bool | None
    path: Path
    detail: str


def is_placeholder_url(url: str | None) -> bool:
    """True when *url* is no usable download URL (null/placeholder/non-http)."""
    if not url or not isinstance(url, str):
        return True
    url = url.strip()
    return not url or url == PLACEHOLDER_URL or not url.startswith(("http://", "https://"))


def resolve_registry_path(registry_path: str | Path | None = None) -> Path:
    """Resolve the registry YAML path (explicit arg > env var > repo layout)."""
    if registry_path is not None:
        return Path(registry_path)
    env_value = os.environ.get(REGISTRY_ENV_VAR)
    if env_value:
        return Path(env_value)
    # Walk up from this file (src layout: parents[3] is the repo root) and
    # fall back to walking up from the CWD; first existing registry wins.
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "models" / "registry.yaml"
        if candidate.exists():
            return candidate
    for parent in Path.cwd().resolve().parents:
        candidate = parent / "models" / "registry.yaml"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parents[3] / "models" / "registry.yaml"


def resolve_models_dir(
    models_dir: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> Path:
    """Resolve the directory holding downloaded checkpoints."""
    if models_dir is not None:
        return Path(models_dir)
    env_value = os.environ.get(MODELS_DIR_ENV_VAR)
    if env_value:
        return Path(env_value)
    return resolve_registry_path(registry_path).parent


def load_registry(registry_path: str | Path | None = None) -> list[ModelInfo]:
    """Parse ``registry.yaml`` into a list of :class:`ModelInfo`."""
    path = resolve_registry_path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Model registry not found at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Model registry must contain a mapping: {path}")
    entries = data.get("models") or []
    if not isinstance(entries, list):
        raise ValueError(f"Model registry 'models' must be a list: {path}")

    models: list[ModelInfo] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Registry entry #{index} must be a mapping in {path}")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Registry entry #{index} missing required string field 'name' in {path}"
            )
        for flag in ("enabled", "verified"):
            if flag in entry and type(entry[flag]) is not bool:
                raise ValueError(
                    f"Registry entry {name!r}: {flag!r} must be a boolean, "
                    f"got {entry[flag]!r} in {path}"
                )
        checkpoint = entry.get("checkpoint") or {}
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Registry entry {name!r}: 'checkpoint' must be a mapping in {path}")
        url = checkpoint.get("url")
        models.append(
            ModelInfo(
                name=name,
                enabled=bool(entry.get("enabled", False)),
                role=str(entry.get("role", "")),
                repo=str(entry.get("repo", "")),
                checkpoint=CheckpointInfo(
                    filename=str(checkpoint.get("filename", "")),
                    url=str(url) if url is not None else None,
                    sha256=(
                        str(checkpoint["sha256"]).lower()
                        if checkpoint.get("sha256") is not None
                        else None
                    ),
                ),
                license=str(entry.get("license", "")),
                source=str(entry.get("source", "")),
                verified=bool(entry.get("verified", False)),
            )
        )
    return models


def list_models(registry_path: str | Path | None = None) -> list[ModelInfo]:
    """List every model in the registry, in registry order."""
    return load_registry(registry_path)


def get_model(name: str, registry_path: str | Path | None = None) -> ModelInfo:
    """Return the registry entry for *name* or raise :class:`ModelNotFoundError`."""
    for model in load_registry(registry_path):
        if model.name == name:
            return model
    raise ModelNotFoundError(
        f"Model '{name}' not found in registry; "
        f"known models: {', '.join(m.name for m in load_registry(registry_path))}"
    )


def verify_model(
    name: str,
    registry_path: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> VerifyResult:
    """Check whether *name*'s checkpoint exists and matches its SHA-256.

    ``sha256_ok`` is ``None`` when it cannot be judged (file missing, or
    the registry has no known hash for the model).
    """
    info = get_model(name, registry_path)
    directory = resolve_models_dir(models_dir, registry_path)
    path = directory / info.checkpoint.filename

    if not path.exists():
        if not info.enabled or is_placeholder_url(info.checkpoint.url):
            detail = (
                f"checkpoint missing at {path}; model is disabled/unverified "
                "in the registry and is not downloadable"
            )
        else:
            detail = f"checkpoint missing at {path}; run `models download {name}`"
        return VerifyResult(
            name=name,
            present=False,
            sha256_ok=None,
            path=path,
            detail=detail,
        )
    if not info.checkpoint.sha256:
        return VerifyResult(
            name=name,
            present=True,
            sha256_ok=None,
            path=path,
            detail=(
                "checkpoint present but registry has no known SHA-256 "
                "(model unverified); cannot confirm integrity"
            ),
        )
    actual = sha256_file(path)
    if actual.lower() == info.checkpoint.sha256.lower():
        return VerifyResult(
            name=name,
            present=True,
            sha256_ok=True,
            path=path,
            detail=f"SHA-256 matches registry ({actual})",
        )
    return VerifyResult(
        name=name,
        present=True,
        sha256_ok=False,
        path=path,
        detail=(
            f"SHA-256 mismatch: registry expects {info.checkpoint.sha256}, "
            f"file hashes to {actual}; re-run `models download {name}`"
        ),
    )
