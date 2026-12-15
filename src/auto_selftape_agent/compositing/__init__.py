"""Compositing: backgrounds, exact alpha blend, subject colour match."""

from auto_selftape_agent.compositing.background import (
    blur_background,
    generate_default_studio,
    iter_background,
    load_background_image,
)
from auto_selftape_agent.compositing.blend import composite
from auto_selftape_agent.compositing.color_match import match_subject_color

__all__ = [
    "blur_background",
    "composite",
    "generate_default_studio",
    "iter_background",
    "load_background_image",
    "match_subject_color",
]
