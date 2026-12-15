"""Streaming SHA-256 helpers for checkpoint verification."""

import hashlib
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path, chunk_size: int = _CHUNK_SIZE) -> str:
    """Return the hex SHA-256 digest of *path*, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
