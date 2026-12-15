import hashlib

from auto_selftape_agent.model_manager.checksum import sha256_file

# FIPS 180-2 known vector: sha256(b"abc")
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_file_known_vector(tmp_path):
    target = tmp_path / "data.bin"
    target.write_bytes(b"abc")

    assert sha256_file(target) == ABC_SHA256
    assert sha256_file(target) == hashlib.sha256(b"abc").hexdigest()


def test_sha256_file_empty(tmp_path):
    target = tmp_path / "empty.bin"
    target.write_bytes(b"")

    assert sha256_file(target) == hashlib.sha256(b"").hexdigest()


def test_sha256_file_large_chunked(tmp_path):
    payload = b"x" * 2_000_005  # spans multiple read chunks
    target = tmp_path / "big.bin"
    target.write_bytes(payload)

    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()
