import numpy as np

from auto_selftape_agent.quality.checks import is_empty_mask, subject_fraction
from auto_selftape_agent.quality.diagnostics import make_before_after, save_png
from auto_selftape_agent.quality.metrics import fractions_to_empty_ratio


def test_subject_fraction_counts_above_half() -> None:
    alpha = np.array([[0.0, 0.6], [0.5, 1.0]], dtype=np.float32)
    assert subject_fraction(alpha) == 0.5


def test_is_empty_mask() -> None:
    assert is_empty_mask(np.zeros((4, 4), dtype=np.float32)) is True
    assert is_empty_mask(np.ones((4, 4), dtype=np.float32)) is False


def test_fractions_to_empty_ratio() -> None:
    assert fractions_to_empty_ratio([0.0, 0.5, 0.0005, 0.2]) == 0.5
    assert fractions_to_empty_ratio([]) == 0.0


def test_make_before_after_side_by_side() -> None:
    a = np.zeros((4, 6, 3), dtype=np.uint8)
    b = np.full((4, 6, 3), 255, dtype=np.uint8)
    out = make_before_after(a, b)
    assert out.shape == (4, 12, 3)


def test_save_png(tmp_path) -> None:
    p = save_png(np.full((4, 4), 0.5, dtype=np.float32), tmp_path / "m.png")
    assert p.is_file()
    p2 = save_png(np.zeros((4, 4, 3), dtype=np.uint8), tmp_path / "c.png")
    assert p2.is_file()
