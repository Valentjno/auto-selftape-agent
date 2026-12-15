"""Person-segmentation provider backed by the *one* MODNet implementation.

This module deliberately does **not** contain a second copy of the MODNet
architecture: it re-exports :class:`MODNetAdapter` from
:mod:`auto_selftape_agent.matting.modnet` (the single real implementation)
and adds the segmentation-flavoured convenience of turning that adapter's
alpha into a binary person mask. Keeping one implementation means the
matting and segmentation views of a frame can never drift apart.
"""

import numpy as np

from auto_selftape_agent.matting.base import AlphaModel
from auto_selftape_agent.matting.modnet import MODNetAdapter, export_alpha_preview
from auto_selftape_agent.segmentation.base import person_mask

__all__ = ["MODNetAdapter", "export_alpha_preview", "predict_person_mask"]


def predict_person_mask(
    model: AlphaModel,
    frame_rgb: np.ndarray,
    device: str,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run an alpha model and return ``(person_mask_uint8, alpha_float32)``."""
    alpha = model.predict_alpha(frame_rgb, device)
    return person_mask(alpha, threshold=threshold), alpha
