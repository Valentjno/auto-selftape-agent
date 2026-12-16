"""Unit tests for compositing: blend, background loading/iteration, blur (Task 6)."""

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from auto_selftape_agent.compositing.background import (
    blur_background,
    iter_background,
    load_background_image,
)
from auto_selftape_agent.compositing.blend import composite


def _solid(h: int, w: int, rgb: tuple[int, int, int]) -> np.ndarray:
    return np.tile(np.array(rgb, dtype=np.uint8), (h, w, 1))


# ---------------------------------------------------------------------------
# composite()
# ---------------------------------------------------------------------------


def test_composite_alpha_zero_returns_bg_exact() -> None:
    frame = _solid(8, 10, (200, 30, 90))
    bg = _solid(8, 10, (10, 220, 40))
    alpha = np.zeros((8, 10), dtype=np.float32)
    np.testing.assert_array_equal(composite(frame, bg, alpha), bg)


def test_composite_alpha_one_returns_frame_exact() -> None:
    frame = _solid(8, 10, (200, 30, 90))
    bg = _solid(8, 10, (10, 220, 40))
    alpha = np.ones((8, 10), dtype=np.float32)
    np.testing.assert_array_equal(composite(frame, bg, alpha), frame)


def test_composite_alpha_half_hand_computed_pixel() -> None:
    frame = np.array([[[100, 150, 200]]], dtype=np.uint8)
    bg = np.array([[[200, 100, 50]]], dtype=np.uint8)
    alpha = np.array([[0.5]], dtype=np.float32)
    out = composite(frame, bg, alpha)
    # round(0.5*fg + 0.5*bg) per channel = (150, 125, 125)
    np.testing.assert_array_equal(out, np.array([[[150, 125, 125]]], dtype=np.uint8))


def test_composite_mixed_alpha_per_pixel() -> None:
    frame = _solid(2, 3, (100, 100, 100))
    bg = _solid(2, 3, (200, 200, 200))
    alpha = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], dtype=np.float32)
    out = composite(frame, bg, alpha)
    expected = np.array(
        [
            [[200, 200, 200], [150, 150, 150], [100, 100, 100]],
            [[100, 100, 100], [150, 150, 150], [200, 200, 200]],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.uint8


def test_composite_shape_mismatch_raises() -> None:
    frame = _solid(8, 10, (1, 2, 3))
    bg = _solid(8, 9, (1, 2, 3))
    alpha = np.zeros((8, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        composite(frame, bg, alpha)
    with pytest.raises(ValueError):
        composite(frame, _solid(8, 10, (1, 2, 3)), np.zeros((8, 9), dtype=np.float32))
    with pytest.raises(ValueError):
        composite(np.zeros((8, 10), dtype=np.uint8), _solid(8, 10, (1, 2, 3)), alpha)


# ---------------------------------------------------------------------------
# load_background_image(): cover centre-crop
# ---------------------------------------------------------------------------


def test_load_background_image_cover_portrait_into_landscape_centre_preserved(
    tmp_path: Path,
) -> None:
    img = np.zeros((80, 40, 3), dtype=np.uint8)  # portrait h=80 w=40
    img[0:30] = (255, 0, 0)  # top red
    img[30:50] = (0, 200, 0)  # centre band green
    img[50:80] = (0, 0, 255)  # bottom blue
    path = tmp_path / "portrait.png"
    Image.fromarray(img).save(path)

    out = load_background_image(path, (80, 40))  # landscape w=80 h=40
    assert out.shape == (40, 80, 3)
    assert out.dtype == np.uint8
    # Centre of the source (green band) must survive the cover crop.
    centre = out[18:22, 38:42]
    np.testing.assert_array_equal(centre, np.tile(np.array([0, 200, 0], dtype=np.uint8), (4, 4, 1)))
    # Stronger: no pure-red or pure-blue source rows survive the crop
    # (a stretch-fit would keep full-strength red/blue bands at the edges);
    # edge rows are resize blends dominated by the centre band's green.
    assert not bool(np.any(np.all(out == np.array([255, 0, 0], dtype=np.uint8), axis=2)))
    assert not bool(np.any(np.all(out == np.array([0, 0, 255], dtype=np.uint8), axis=2)))
    assert int(out[0, 40, 1]) > int(out[0, 40, 0])


def test_load_background_image_solid_colour_any_size(tmp_path: Path) -> None:
    path = tmp_path / "solid.png"
    Image.fromarray(_solid(10, 10, (123, 45, 67))).save(path)
    out = load_background_image(path, (33, 21))
    assert out.shape == (21, 33, 3)
    np.testing.assert_array_equal(out, _solid(21, 33, (123, 45, 67)))


def test_load_background_image_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_background_image(tmp_path / "nope.png", (10, 10))


def test_load_background_image_unknown_suffix_raises(tmp_path: Path) -> None:
    path = tmp_path / "bg.txt"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_background_image(path, (10, 10))


# ---------------------------------------------------------------------------
# iter_background(): images
# ---------------------------------------------------------------------------


def test_iter_background_image_count_and_identical_frames(tmp_path: Path) -> None:
    path = tmp_path / "bg.png"
    Image.fromarray(_solid(20, 30, (90, 80, 70))).save(path)
    frames = list(iter_background(path, (48, 36), fps=25.0, duration_s=1.3))
    assert len(frames) == math.ceil(25.0 * 1.3)  # 33
    for f in frames:
        assert f.shape == (36, 48, 3)
        np.testing.assert_array_equal(f, frames[0])


def test_iter_background_zero_duration_yields_nothing(tmp_path: Path) -> None:
    path = tmp_path / "bg.png"
    Image.fromarray(_solid(10, 10, (1, 2, 3))).save(path)
    assert list(iter_background(path, (10, 10), fps=25.0, duration_s=0.0)) == []


def test_iter_background_missing_and_unknown_suffix(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(iter_background(tmp_path / "nope.png", (10, 10), 25.0, 1.0))
    weird = tmp_path / "bg.gif"
    weird.write_bytes(b"GIF89a")
    with pytest.raises(ValueError):
        list(iter_background(weird, (10, 10), 25.0, 1.0))


def test_iter_background_invalid_fps_or_duration(tmp_path: Path) -> None:
    path = tmp_path / "bg.png"
    Image.fromarray(_solid(10, 10, (1, 2, 3))).save(path)
    with pytest.raises(ValueError):
        list(iter_background(path, (10, 10), fps=0.0, duration_s=1.0))
    with pytest.raises(ValueError):
        list(iter_background(path, (10, 10), fps=25.0, duration_s=-1.0))


# ---------------------------------------------------------------------------
# iter_background(): video loop / trim / resample (ffmpeg-generated fixture)
# ---------------------------------------------------------------------------


def _make_tiny_video(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not available to generate the tiny video fixture")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    colours = [(255, 0, 0), (0, 220, 0), (0, 0, 255), (255, 220, 0)]
    for i, c in enumerate(colours):
        Image.fromarray(_solid(48, 64, c)).save(frames_dir / f"f{i:02d}.png")
    out = tmp_path / "bg.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            "10",
            "-i",
            str(frames_dir / "f%02d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def _dominant_channel(frame: np.ndarray) -> int:
    return int(np.argmax(frame.reshape(-1, 3).mean(axis=0)))


def test_iter_background_video_loops_to_exact_count(tmp_path: Path) -> None:
    video = _make_tiny_video(tmp_path)
    frames = list(iter_background(video, (64, 48), fps=10.0, duration_s=1.0))
    assert len(frames) == 10
    assert all(f.shape == (48, 64, 3) for f in frames)
    # Source: 4 frames @10fps (R, G, B, R+G=yellow). Loop -> R,G,B,Y,R,G,B,Y,R,G
    expected_dominant = [0, 1, 2, 0, 0, 1, 2, 0, 0, 1]
    assert [_dominant_channel(f) for f in frames] == expected_dominant


def test_iter_background_video_trims_to_exact_count(tmp_path: Path) -> None:
    video = _make_tiny_video(tmp_path)
    frames = list(iter_background(video, (64, 48), fps=10.0, duration_s=0.25))
    assert len(frames) == 3  # ceil(10 * 0.25)
    assert all(f.shape == (48, 64, 3) for f in frames)


def test_iter_background_video_resamples_fps_by_frame_stepping(tmp_path: Path) -> None:
    video = _make_tiny_video(tmp_path)
    # 10fps source -> 20fps target over 0.2s: src indices floor(i*0.5) = 0,0,1,1
    frames = list(iter_background(video, (64, 48), fps=20.0, duration_s=0.2))
    assert len(frames) == 4
    assert [_dominant_channel(f) for f in frames] == [0, 0, 1, 1]


def test_iter_background_video_cover_resizes(tmp_path: Path) -> None:
    video = _make_tiny_video(tmp_path)  # 64x48 landscape source
    frames = list(iter_background(video, (32, 96), fps=10.0, duration_s=0.1))
    assert len(frames) == 1
    assert frames[0].shape == (96, 32, 3)


# ---------------------------------------------------------------------------
# blur_background()
# ---------------------------------------------------------------------------


def test_blur_background_zero_identity_exact() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    np.testing.assert_array_equal(blur_background(img, 0.0), img)


def test_blur_background_positive_strength_smooths() -> None:
    checker = ((np.indices((32, 32)).sum(axis=0) // 4) % 2 * 255).astype(np.uint8)
    img = np.tile(checker[:, :, None], (1, 1, 3))
    blurred = blur_background(img, 1.0)
    assert blurred.shape == img.shape
    assert float(blurred.std()) < float(img.std()) * 0.5
    assert not np.array_equal(blurred, img)


def test_blur_background_invalid_strength_raises() -> None:
    img = _solid(4, 4, (1, 2, 3))
    with pytest.raises(ValueError):
        blur_background(img, -0.1)
    with pytest.raises(ValueError):
        blur_background(img, 1.1)
