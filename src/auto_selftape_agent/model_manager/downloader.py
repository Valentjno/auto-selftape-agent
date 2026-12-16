"""Checkpoint downloading: streaming, resume, verify-then-rename.

Downloads go to ``<filename>.part`` in the models directory and are
renamed to the final filename only after the SHA-256 matches the
registry. On mismatch the ``.part`` file is deleted and
:class:`ChecksumMismatchError` is raised — a corrupt checkpoint never
lands under the final name.

Two URL kinds are supported:

- plain ``https://`` URLs (streaming via httpx), with resume via the
  ``Range`` header when the server honours it (HTTP 206 appends, HTTP
  200 restarts from scratch);
- Google Drive file URLs (the official MODNet checkpoints are hosted
  there, see ``models/registry.yaml``), downloaded with the
  ``drive.usercontent.google.com`` confirm-token flow via httpx — no
  extra ``gdown`` dependency is required. If Drive answers with its
  HTML virus-scan interstitial instead of the file, the confirm token /
  download link is parsed from that page and the request retried once.
"""

import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

import httpx

from auto_selftape_agent.model_manager.checksum import sha256_file
from auto_selftape_agent.model_manager.registry import (
    ChecksumMismatchError,
    ModelNotVerifiedError,
    get_model,
    is_placeholder_url,
    resolve_models_dir,
)

ProgressCallback = Callable[[int, int | None], None]

_CHUNK_SIZE = 1024 * 1024
_TIMEOUT = httpx.Timeout(120.0, connect=30.0)

INSTALLED_RECORD_NAME = "installed.json"


def _is_google_drive_url(url: str) -> bool:
    return "drive.google.com" in url or "drive.usercontent.google.com" in url


def extract_drive_file_id(url: str) -> str:
    """Extract the file id from a Google Drive file URL.

    Raises :class:`ModelNotVerifiedError` for folder URLs (a folder is
    not a single checkpoint file) and plain :class:`ValueError` when no
    file id can be found.
    """
    if "/drive/folders/" in url or "folders/" in url and "id=" not in url:
        raise ModelNotVerifiedError(
            f"Google Drive folder URL cannot be downloaded as a single file: {url}"
        )
    for pattern in (
        r"[?&]id=([\w-]+)",
        r"/file/d/([\w-]+)",
        r"drive\.usercontent\.google\.com/download\?[^#]*\bid=([\w-]+)",
    ):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Cannot extract a Google Drive file id from URL: {url}")


def _total_from_response(response: httpx.Response, already: int) -> int | None:
    content_range = response.headers.get("content-range", "")
    if "/" in content_range:
        total = content_range.rsplit("/", 1)[1].strip()
        if total.isdigit():
            return int(total)
    length = response.headers.get("content-length", "")
    if length.isdigit():
        return already + int(length)
    return None


def _stream_response_to_part(
    response: httpx.Response,
    part_path: Path,
    *,
    append: bool,
    already: int,
    progress_callback: ProgressCallback | None,
) -> None:
    total = _total_from_response(response, already if append else 0)
    downloaded = already if append else 0
    with part_path.open("ab" if append else "wb") as handle:
        for chunk in response.iter_bytes(_CHUNK_SIZE):
            if not chunk:
                continue
            handle.write(chunk)
            downloaded += len(chunk)
            if progress_callback is not None:
                progress_callback(downloaded, total)


def _download_http(
    url: str,
    part_path: Path,
    progress_callback: ProgressCallback | None,
) -> None:
    offset = part_path.stat().st_size if part_path.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with httpx.Client(follow_redirects=True, timeout=_TIMEOUT) as client:
        with client.stream("GET", url, headers=headers) as response:
            if response.status_code == 416 and offset:
                # Range not satisfiable for the partial file: restart clean.
                part_path.unlink(missing_ok=True)
                with client.stream("GET", url) as retry:
                    retry.raise_for_status()
                    _stream_response_to_part(
                        retry,
                        part_path,
                        append=False,
                        already=0,
                        progress_callback=progress_callback,
                    )
                return
            response.raise_for_status()
            append = response.status_code == 206 and offset > 0
            _stream_response_to_part(
                response,
                part_path,
                append=append,
                already=offset if append else 0,
                progress_callback=progress_callback,
            )


def _drive_download_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def _parse_drive_interstitial(html: str, file_id: str) -> str | None:
    """Find a retry URL in Drive's HTML virus-scan interstitial page."""
    href_match = re.search(r'href="([^"]*confirm=[^"]+)"', html)
    if href_match:
        return urljoin("https://drive.google.com/", href_match.group(1))
    token_match = re.search(r"confirm=([\w\-]+)", html)
    if token_match:
        return (
            "https://drive.google.com/uc?export=download"
            f"&id={file_id}&confirm={token_match.group(1)}"
        )
    form_match = re.search(r'<form[^>]+action="([^"]+)"', html)
    if form_match:
        return urljoin("https://drive.google.com/", form_match.group(1))
    return None


def _download_drive_once(
    client: httpx.Client,
    url: str,
    part_path: Path,
    offset: int,
    progress_callback: ProgressCallback | None,
) -> str | None:
    """Stream one Drive GET. Returns interstitial HTML, or None on success."""
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", url, headers=headers) as response:
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type:
            return response.read().decode("utf-8", errors="replace")
        if response.status_code == 416 and offset:
            part_path.unlink(missing_ok=True)
            with client.stream("GET", url) as retry:
                retry.raise_for_status()
                _stream_response_to_part(
                    retry,
                    part_path,
                    append=False,
                    already=0,
                    progress_callback=progress_callback,
                )
            return None
        response.raise_for_status()
        append = response.status_code == 206 and offset > 0
        _stream_response_to_part(
            response,
            part_path,
            append=append,
            already=offset if append else 0,
            progress_callback=progress_callback,
        )
        return None


def _download_drive(
    url: str,
    part_path: Path,
    progress_callback: ProgressCallback | None,
) -> None:
    file_id = extract_drive_file_id(url)
    download_url = _drive_download_url(file_id)
    offset = part_path.stat().st_size if part_path.exists() else 0
    with httpx.Client(follow_redirects=True, timeout=_TIMEOUT) as client:
        interstitial = _download_drive_once(
            client, download_url, part_path, offset, progress_callback
        )
        if interstitial is None:
            return
        retry_url = _parse_drive_interstitial(interstitial, file_id)
        if retry_url is None:
            raise RuntimeError(
                "Google Drive returned an HTML interstitial page and no "
                "download/confirm link could be parsed from it; "
                f"refusing to save it as a checkpoint (url: {url})"
            )
        offset = part_path.stat().st_size if part_path.exists() else 0
        interstitial = _download_drive_once(client, retry_url, part_path, offset, progress_callback)
        if interstitial is not None:
            raise RuntimeError(
                "Google Drive still returned an HTML interstitial page "
                f"after the confirm-token retry (url: {url})"
            )


def download_to_part(
    url: str,
    part_path: Path,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Download *url* to *part_path* (Drive-aware), resuming if possible."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_google_drive_url(url):
        _download_drive(url, part_path, progress_callback)
    else:
        _download_http(url, part_path, progress_callback)


def _load_install_record(models_dir: Path) -> dict:
    record_path = models_dir / INSTALLED_RECORD_NAME
    if not record_path.exists():
        return {}
    try:
        data = json.loads(record_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # Quarantine the unreadable record instead of silently discarding
        # every model's provenance on the next write.
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        quarantined = record_path.with_name(f"{INSTALLED_RECORD_NAME}.corrupt-{stamp}")
        try:
            os.replace(record_path, quarantined)
        except OSError:
            pass
        return {}
    return data if isinstance(data, dict) else {}


def _write_install_record(models_dir: Path, entry: dict) -> None:
    record = _load_install_record(models_dir)
    record[entry["name"]] = entry
    record_path = models_dir / INSTALLED_RECORD_NAME
    tmp_path = record_path.with_name(record_path.name + ".tmp")
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, record_path)


def download_model(
    name: str,
    registry_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Download, verify and install the checkpoint for *name*.

    Refuses (raising :class:`ModelNotVerifiedError`, creating no file)
    disabled models and models without a verified real URL + SHA-256.
    On checksum mismatch the partial file is deleted and
    :class:`ChecksumMismatchError` is raised. Returns the final path.
    """
    info = get_model(name, registry_path)
    directory = resolve_models_dir(models_dir, registry_path)

    if not info.enabled:
        raise ModelNotVerifiedError(
            f"Model '{name}' is disabled in the registry "
            f"(enabled: false); refusing to download it. "
            "Enable it in models/registry.yaml only after verifying its "
            "official source."
        )
    if is_placeholder_url(info.checkpoint.url) or not info.verified:
        raise ModelNotVerifiedError(
            f"Model '{name}' has no verified download source "
            f"(url={info.checkpoint.url!r}, verified={info.verified}); "
            "refusing to download. Verify the official source, then record "
            "its real URL + SHA-256 in models/registry.yaml."
        )
    if not info.checkpoint.sha256:
        raise ModelNotVerifiedError(
            f"Model '{name}' has no known SHA-256 in the registry; "
            "refusing to download an unverifiable checkpoint."
        )

    final_path = directory / info.checkpoint.filename
    part_path = directory / (info.checkpoint.filename + ".part")
    expected = info.checkpoint.sha256.lower()

    if final_path.exists() and sha256_file(final_path).lower() == expected:
        _write_installed_record_for(directory, info, expected)
        return final_path

    directory.mkdir(parents=True, exist_ok=True)
    download_to_part(info.checkpoint.url, part_path, progress_callback)

    actual = sha256_file(part_path)
    if actual.lower() != expected:
        part_path.unlink(missing_ok=True)
        raise ChecksumMismatchError(name, expected, actual.lower())

    os.replace(part_path, final_path)
    _write_installed_record_for(directory, info, expected)
    return final_path


def _write_installed_record_for(directory: Path, info, sha256: str) -> None:
    from auto_selftape_agent import __version__

    _write_install_record(
        directory,
        {
            "name": info.name,
            "version": __version__,
            "filename": info.checkpoint.filename,
            "source_url": info.checkpoint.url,
            "sha256": sha256,
            "license": info.license,
            "verified": info.verified,
            "downloaded_at": datetime.now(UTC).isoformat(),
        },
    )


def remove_model(
    name: str,
    registry_path: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> None:
    """Delete *name*'s checkpoint file and its install record entry.

    Raises :class:`ModelNotFoundError` for unknown models. A known
    model whose file is already absent is cleaned up silently.
    """
    info = get_model(name, registry_path)
    directory = resolve_models_dir(models_dir, registry_path)

    (directory / info.checkpoint.filename).unlink(missing_ok=True)
    (directory / (info.checkpoint.filename + ".part")).unlink(missing_ok=True)

    record = _load_install_record(directory)
    if name in record:
        del record[name]
        record_path = directory / INSTALLED_RECORD_NAME
        tmp_path = record_path.with_name(record_path.name + ".tmp")
        tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, record_path)
