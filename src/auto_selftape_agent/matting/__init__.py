"""Portrait matting: the ``AlphaModel`` protocol and the MODNet adapter.

``MODNetAdapter`` (in :mod:`.modnet`) is the project's one real MODNet
implementation; the network weights/architecture attribution lives in
:mod:`._modnet_arch`.
"""

from auto_selftape_agent.matting.base import AlphaModel, export_alpha_preview
from auto_selftape_agent.matting.modnet import MODNetAdapter

__all__ = ["AlphaModel", "MODNetAdapter", "export_alpha_preview"]
