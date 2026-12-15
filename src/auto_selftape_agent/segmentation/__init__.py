"""Segmentation helpers: binary person masks derived from alpha mattes.

The MODNet adapter itself lives in :mod:`auto_selftape_agent.matting.modnet`
(single implementation); :mod:`.modnet` re-exports it as the person-mask
provider.
"""

from auto_selftape_agent.segmentation.base import mask_fraction, person_mask

__all__ = ["mask_fraction", "person_mask"]
