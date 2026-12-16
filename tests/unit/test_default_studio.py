"""Unit tests for the deterministic default-studio generator (Task 6)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from auto_selftape_agent.compositing.background import generate_default_studio


def _patch_mean(img: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    return float(img[y0:y1, x0:x1].mean())


def test_default_studio_exists_with_exact_shape(tmp_path: Path) -> None:
    path = tmp_path / "studio.png"
    result = generate_default_studio(320, 180, path)

    assert result == path
    assert path.is_file()
    arr = np.asarray(Image.open(path).convert("RGB"))
    assert arr.shape == (180, 320, 3)
    assert arr.dtype == np.uint8


def test_default_studio_deterministic_two_calls(tmp_path: Path) -> None:
    first = tmp_path / "a.png"
    second = tmp_path / "nested" / "b.png"
    generate_default_studio(200, 120, first)
    generate_default_studio(200, 120, second)

    arr1 = np.asarray(Image.open(first).convert("RGB"))
    arr2 = np.asarray(Image.open(second).convert("RGB"))
    np.testing.assert_array_equal(arr1, arr2)
    # Stronger: identical encoded bytes (no timestamps/randomness in the PNG).
    assert first.read_bytes() == second.read_bytes()


def test_default_studio_centre_brighter_than_corners(tmp_path: Path) -> None:
    path = tmp_path / "studio.png"
    generate_default_studio(320, 240, path)
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)

    centre = _patch_mean(arr, 108, 132, 148, 172)
    corners = np.mean(
        [
            _patch_mean(arr, 0, 24, 0, 32),
            _patch_mean(arr, 0, 24, 288, 320),
            _patch_mean(arr, 216, 240, 0, 32),
            _patch_mean(arr, 216, 240, 288, 320),
        ]
    )
    assert centre > corners


def test_default_studio_is_dark_and_textured(tmp_path: Path) -> None:
    # Pin the dark-charcoal textured look (reference backdrop: overall mean
    # ~82/255 with strong centre-to-corner falloff and visible grain).
    path = tmp_path / "studio.png"
    generate_default_studio(320, 240, path)
    arr = np.asarray(Image.open(path).convert("L")).astype(np.float64)

    assert float(arr.mean()) < 110.0  # dark overall, not a light grey wall
    assert float(arr.std()) > 8.0  # mottled texture, not a flat gradient
    centre = _patch_mean(arr, 108, 132, 148, 172)
    corners = _patch_mean(arr, 0, 24, 0, 32)
    assert centre > corners + 25.0  # strong soft-centre falloff


def test_default_studio_grey_centre_cleaner_than_corners(tmp_path: Path) -> None:
    # Corrected texture placement: mottling concentrates at the borders and
    # the centre stays clean (low local std) while remaining brightest.
    path = tmp_path / "studio.png"
    generate_default_studio(320, 180, path, variant="grey")
    arr = np.asarray(Image.open(path).convert("L")).astype(np.float64)

    centre_std = float(arr[78:102, 148:172].std())
    corner_std = float(arr[0:24, 0:24].std())
    assert centre_std < corner_std


def test_default_studio_cream_variant_is_warm_and_darkens_at_sides(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cream.png"
    generate_default_studio(320, 180, path, variant="cream")
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)

    centre = arr[78:102, 148:172].reshape(-1, 3).mean(axis=0)
    corner = arr[0:24, 0:24].reshape(-1, 3).mean(axis=0)
    assert float(arr.mean()) > 170.0  # bright cream overall
    assert centre[0] > centre[2] + 10.0  # warm tint (R > B at centre)
    assert float(centre.mean()) > float(corner.mean()) + 40.0  # sides darken


def test_default_studio_unknown_variant_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown default studio variant"):
        generate_default_studio(160, 120, tmp_path / "x.png", variant="plaid")


def test_default_studio_no_pure_black_or_white_rows(tmp_path: Path) -> None:
    path = tmp_path / "studio.png"
    generate_default_studio(160, 120, path)
    arr = np.asarray(Image.open(path).convert("RGB"))

    assert int(arr.min()) > 0
    assert int(arr.max()) < 255
    assert not any(bool((row == 0).all()) for row in arr)
    assert not any(bool((row == 255).all()) for row in arr)


def test_default_studio_rejects_non_positive_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate_default_studio(0, 100, tmp_path / "x.png")
    with pytest.raises(ValueError):
        generate_default_studio(100, -5, tmp_path / "x.png")
