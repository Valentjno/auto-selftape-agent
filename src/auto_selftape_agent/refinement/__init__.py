"""Alpha refinement: edge-band-only matte tidy-up (disable-able).

No ``trimap.py`` in v0.1.0: ViTMatte (which would need a trimap) is disabled
until its checkpoint is verified (Tasks 3-4).
"""

from auto_selftape_agent.refinement.alpha import refine_alpha
from auto_selftape_agent.refinement.edges import soft_edge_band

__all__ = ["refine_alpha", "soft_edge_band"]
