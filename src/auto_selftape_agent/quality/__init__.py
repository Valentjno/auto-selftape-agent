"""Quality checks, metrics and diagnostics for rendered runs."""

from auto_selftape_agent.quality.checks import is_empty_mask, subject_fraction
from auto_selftape_agent.quality.diagnostics import (
    make_before_after,
    save_diagnostics,
    save_png,
)
from auto_selftape_agent.quality.metrics import (
    fractions_to_empty_ratio,
    mean_mask_variation,
)

__all__ = [
    "fractions_to_empty_ratio",
    "is_empty_mask",
    "make_before_after",
    "mean_mask_variation",
    "save_diagnostics",
    "save_png",
    "subject_fraction",
]
