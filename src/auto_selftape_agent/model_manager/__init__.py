"""Registry-based Model Manager (download/verify checkpoints separately).

Pinned API: ``list_models``, ``download_model``, ``verify_model``,
``show_model_license``, ``remove_model``.
"""

from auto_selftape_agent.model_manager.downloader import download_model, remove_model
from auto_selftape_agent.model_manager.licenses import show_model_license
from auto_selftape_agent.model_manager.registry import (
    PLACEHOLDER_URL,
    CheckpointInfo,
    ChecksumMismatchError,
    ModelInfo,
    ModelNotFoundError,
    ModelNotVerifiedError,
    VerifyResult,
    get_model,
    list_models,
    verify_model,
)

__all__ = [
    "PLACEHOLDER_URL",
    "CheckpointInfo",
    "ChecksumMismatchError",
    "ModelInfo",
    "ModelNotFoundError",
    "ModelNotVerifiedError",
    "VerifyResult",
    "download_model",
    "get_model",
    "list_models",
    "remove_model",
    "show_model_license",
    "verify_model",
]
