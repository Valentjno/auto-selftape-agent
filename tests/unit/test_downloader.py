"""Downloader tests against a local stdlib HTTP server (no network)."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from auto_selftape_agent.model_manager import (
    ChecksumMismatchError,
    ModelNotFoundError,
    ModelNotVerifiedError,
    download_model,
    remove_model,
    verify_model,
)

PAYLOAD = b"fake-checkpoint-bytes-" * 5000


class _Handler(BaseHTTPRequestHandler):
    payload = PAYLOAD
    support_range = True

    def do_GET(self):  # noqa: N802 - stdlib name
        start = 0
        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes=") and self.support_range:
            try:
                start = int(range_header.split("=", 1)[1].split("-")[0] or 0)
            except ValueError:
                start = 0
        if start:
            body = self.payload[start:]
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}"
            )
        else:
            body = self.payload
            self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test server
        pass


@pytest.fixture()
def server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/file.bin", server
    finally:
        server.shutdown()
        server.server_close()


def _write_registry(models_dir, *, url, sha256, enabled=True, verified=True, filename="model.ckpt"):
    models_dir.mkdir(parents=True, exist_ok=True)
    sha = "null" if sha256 is None else f'"{sha256}"'
    url_yaml = "null" if url is None else f'"{url}"'
    (models_dir / "registry.yaml").write_text(
        "models:\n"
        "  - name: testmodel\n"
        f"    enabled: {str(enabled).lower()}\n"
        "    role: primary_portrait_matting\n"
        "    repo: https://example.invalid/repo\n"
        "    checkpoint:\n"
        f"      filename: {filename}\n"
        f"      url: {url_yaml}\n"
        f"      sha256: {sha}\n"
        "    license: Apache-2.0\n"
        "    source: https://example.invalid/repo\n"
        f"    verified: {str(verified).lower()}\n"
    )
    return models_dir / "registry.yaml"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_download_placeholder_url_refused_no_file(tmp_path):
    models_dir = tmp_path / "models"
    registry = _write_registry(
        models_dir,
        url="DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE",
        sha256=None,
        verified=False,
    )

    with pytest.raises(ModelNotVerifiedError):
        download_model("testmodel", registry_path=registry)

    assert list(models_dir.iterdir()) == [registry]


def test_download_null_url_refused_no_file(tmp_path):
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=None, sha256=None, verified=False)

    with pytest.raises(ModelNotVerifiedError):
        download_model("testmodel", registry_path=registry)

    assert not (models_dir / "model.ckpt").exists()
    assert not (models_dir / "model.ckpt.part").exists()


def test_download_unknown_model_raises(tmp_path):
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url="http://127.0.0.1:9/x", sha256=_sha(PAYLOAD))

    with pytest.raises(ModelNotFoundError):
        download_model("nope", registry_path=registry)


def test_download_disabled_model_refused(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD), enabled=False)

    with pytest.raises(ModelNotVerifiedError):
        download_model("testmodel", registry_path=registry)

    assert not (models_dir / "model.ckpt").exists()


def test_successful_download_rename_and_install_record(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD))
    progress = []

    out = download_model(
        "testmodel",
        registry_path=registry,
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert out == models_dir / "model.ckpt"
    assert out.read_bytes() == PAYLOAD
    assert not (models_dir / "model.ckpt.part").exists()
    assert progress, "progress callback must be invoked"

    record_path = models_dir / "installed.json"
    assert record_path.exists()
    record = json.loads(record_path.read_text())
    entry = record["testmodel"]
    assert entry["name"] == "testmodel"
    assert entry["source_url"] == url
    assert entry["sha256"] == _sha(PAYLOAD)
    assert entry["license"] == "Apache-2.0"
    assert entry["verified"] is True
    assert entry["downloaded_at"]  # ISO8601 string present

    result = verify_model("testmodel", registry_path=registry)
    assert result.present is True
    assert result.sha256_ok is True


def test_checksum_mismatch_raises_and_cleans_up(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(b"different bytes"))

    with pytest.raises(ChecksumMismatchError):
        download_model("testmodel", registry_path=registry)

    assert not (models_dir / "model.ckpt").exists()
    assert not (models_dir / "model.ckpt.part").exists()


def test_resume_from_part_file(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD))
    (models_dir / "model.ckpt.part").write_bytes(PAYLOAD[:12345])

    out = download_model("testmodel", registry_path=registry)

    assert out.read_bytes() == PAYLOAD
    assert not (models_dir / "model.ckpt.part").exists()


def test_server_ignoring_range_restarts_cleanly(tmp_path, server_url):
    url, server = server_url
    server.RequestHandlerClass.support_range = False
    try:
        models_dir = tmp_path / "models"
        registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD))
        (models_dir / "model.ckpt.part").write_bytes(b"stale-garbage")

        out = download_model("testmodel", registry_path=registry)

        assert out.read_bytes() == PAYLOAD
    finally:
        server.RequestHandlerClass.support_range = True


def test_verify_model_mismatch_state(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD))
    (models_dir / "model.ckpt").write_bytes(b"tampered")

    result = verify_model("testmodel", registry_path=registry)

    assert result.present is True
    assert result.sha256_ok is False
    assert "mismatch" in result.detail.lower()


def test_remove_model(tmp_path, server_url):
    url, _server = server_url
    models_dir = tmp_path / "models"
    registry = _write_registry(models_dir, url=url, sha256=_sha(PAYLOAD))
    download_model("testmodel", registry_path=registry)
    assert (models_dir / "model.ckpt").exists()

    remove_model("testmodel", registry_path=registry)

    assert not (models_dir / "model.ckpt").exists()
    record = json.loads((models_dir / "installed.json").read_text())
    assert "testmodel" not in record

    with pytest.raises(ModelNotFoundError):
        remove_model("nope", registry_path=registry)


def test_corrupt_install_record_is_quarantined(tmp_path):
    from auto_selftape_agent.model_manager.downloader import _load_install_record

    record = tmp_path / "installed.json"
    record.write_text("{not json", encoding="utf-8")

    assert _load_install_record(tmp_path) == {}
    assert not record.exists()
    quarantined = list(tmp_path.glob("installed.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{not json"
