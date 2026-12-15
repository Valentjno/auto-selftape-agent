"""The one real MODNet implementation: ``MODNetAdapter``.

Architecture provenance
-----------------------
The network itself lives in :mod:`auto_selftape_agent.matting._modnet_arch`,
adapted from the upstream Apache-2.0 MODNet implementation
(https://github.com/ZHKKKe/MODNet, ``src/models/modnet.py`` +
``src/models/backbones/``) -- see that module's header for attribution and
the list of local adaptations. This module is the *only* MODNet
implementation in the project: ``segmentation.modnet`` re-exports this
adapter instead of copying the architecture.

Inference conventions follow the upstream demos
(``demo/image_matting/colab/inference.py`` and
``demo/video_matting/custom/run.py``), adapted to our uint8 RGB -> float32
alpha contract:

- tensor = ``frame / 255`` then ``Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))``;
- spatial dims must be multiples of 32 (upstream truncates:
  ``dim - dim % 32``), the frame is resized to the inference size and the
  matte is resized back (bilinear here, per the pinned interface);
- batch size 1, ``torch.inference_mode()``, FP32 only.

Precision policy (no silent fallback): only ``precision="fp32"`` is
implemented and tested in v0.1.0. ``precision="fp16"`` raises
``NotImplementedError`` at construction time rather than being accepted and
ignored -- FP16 is a later, separately tested option.
"""

import gc
from collections import OrderedDict
from pathlib import Path

import numpy as np

from auto_selftape_agent.matting.base import export_alpha_preview

__all__ = ["MODNetAdapter", "export_alpha_preview"]


def _strip_module_prefix(state_dict: dict) -> OrderedDict:
    """Strip a leading ``module.`` (DataParallel) prefix from state-dict keys.

    Official MODNet checkpoints are saved from a ``nn.DataParallel`` wrapper,
    so every key starts with ``module.``; our model is not wrapped. Keys
    without the prefix are passed through unchanged.
    """
    stripped: OrderedDict = OrderedDict()
    for key, value in state_dict.items():
        new_key = key
        while new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        stripped[new_key] = value
    return stripped


def _inference_size(height: int, width: int, max_long_edge: int) -> tuple[int, int]:
    """Upstream-style inference size: cap long edge, then multiple of 32.

    Mirrors the upstream demos: if the long edge exceeds ``max_long_edge``
    scale down proportionally (never upscale beyond it), then truncate each
    dim to a multiple of 32 (``dim - dim % 32``), with a 32px floor so tiny
    frames cannot collapse to a zero-sized tensor.
    """
    longest = max(height, width)
    if longest > max_long_edge:
        scale = max_long_edge / longest
        infer_w = int(round(width * scale))
        infer_h = int(round(height * scale))
    else:
        infer_w, infer_h = width, height
    infer_w = max(32, infer_w - infer_w % 32)
    infer_h = max(32, infer_h - infer_h % 32)
    return infer_h, infer_w


def _frame_to_float_tensor(frame_rgb: np.ndarray):
    """uint8 RGB (or float 0..1) -> normalized float tensor ``(1, 3, H, W)``."""
    import torch

    if frame_rgb.dtype == np.uint8:
        array = frame_rgb.astype(np.float32) / 255.0
    elif np.issubdtype(frame_rgb.dtype, np.floating):
        array = frame_rgb.astype(np.float32)
        if array.size and (float(array.min()) < 0.0 or float(array.max()) > 1.0):
            raise ValueError("float frame_rgb must be in [0, 1]; got values outside")
    else:
        raise ValueError(f"frame_rgb must be uint8 or float in [0, 1], got {frame_rgb.dtype}")
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
    # Upstream demos: ToTensor() ([/255]) then Normalize((0.5,)*3, (0.5,)*3).
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0)


class MODNetAdapter:
    """MODNet portrait-matting adapter (the project's one real implementation).

    Lifecycle: construct -> ``load(checkpoint, device)`` -> ``predict_alpha``
    per frame -> ``unload()``. ``unload`` deletes the model and empties the
    CUDA cache so only one heavy model is resident at a time (plan global
    constraint for the 6 GB GPU). Calling ``load`` again first unloads.
    """

    name = "modnet"

    def __init__(self, max_long_edge: int = 768, precision: str = "fp32") -> None:
        precision = str(precision).lower().strip()
        if precision != "fp32":
            raise NotImplementedError(
                f"MODNetAdapter precision {precision!r} is not implemented: "
                "v0.1.0 runs FP32 only (fp16 is a later, separately tested "
                "option). Pass precision='fp32'."
            )
        if int(max_long_edge) < 32:
            raise ValueError(f"max_long_edge must be >= 32, got {max_long_edge}")
        self.max_long_edge = int(max_long_edge)
        self.precision = precision
        self._model = None
        self._checkpoint: Path | None = None
        self._device: str | None = None

    @property
    def model(self):
        """The loaded ``torch.nn.Module``, or ``None`` when not loaded."""
        return self._model

    def load(self, checkpoint: Path, device: str) -> None:
        """Load a MODNet checkpoint (``module.`` prefix stripped), eval mode."""
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MODNet checkpoint not found: {checkpoint}")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed; install the AI extra "
                "(scripts/install_wsl.sh or pip install -e '.[ai]')"
            ) from exc
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"device {device!r} requested but CUDA is not available; "
                "choose_device() should have returned 'cpu' in this case"
            )
        if self._model is not None:
            self.unload()

        from auto_selftape_agent.matting._modnet_arch import MODNetArch

        try:
            state = torch.load(checkpoint, map_location=resolved, weights_only=True)
        except TypeError as exc:
            # Never fall back to unrestricted pickle loading: on torch
            # without weights_only support this surfaces as TypeError.
            raise RuntimeError(
                f"checkpoint {checkpoint} could not be loaded with weights_only=True "
                f"({exc}); the checkpoint or installed torch is incompatible -- "
                "upgrade torch to >= 2.0 (weights_only loading is required; "
                "unrestricted pickle fallback is not supported)"
            ) from exc
        if not isinstance(state, dict):
            raise RuntimeError(
                f"checkpoint {checkpoint} does not contain a state_dict "
                f"(got {type(state).__name__}); refusing to guess its format"
            )
        state = _strip_module_prefix(state)
        model = MODNetArch(backbone_arch="mobilenetv2")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"checkpoint {checkpoint} is incompatible with the vendored "
                f"MODNet architecture (strict load): {exc}"
            ) from exc
        model.to(resolved)
        model.eval()
        self._model = model
        self._checkpoint = checkpoint
        self._device = str(resolved)

    def unload(self) -> None:
        """Free the model (``del`` + CUDA cache empty). Idempotent."""
        had_model = self._model is not None
        self._model = None
        self._checkpoint = None
        self._device = None
        gc.collect()
        if had_model:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def predict_alpha(self, frame_rgb: np.ndarray, device: str) -> np.ndarray:
        """Predict a float32 alpha matte at the input frame's exact HxW.

        The frame is resized internally to the inference size (long edge
        capped at ``max_long_edge``, dims truncated to multiples of 32 as
        upstream), run in FP32 under ``torch.inference_mode()``, and the
        matte is resized back bilinearly, clipped to ``[0, 1]``.
        """
        if self._model is None:
            raise RuntimeError("MODNetAdapter is not loaded; call load(checkpoint, device) first")
        import torch
        import torch.nn.functional as F

        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame_rgb must be HxWx3 RGB, got shape {frame.shape}")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if height == 0 or width == 0:
            raise ValueError("frame_rgb must be non-empty")
        # The loaded model's device is authoritative (load() placed it there);
        # `device` is the caller's placement hint from choose_device().
        model_device = next(self._model.parameters()).device
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"device {device!r} requested but CUDA is not available")

        infer_h, infer_w = _inference_size(height, width, self.max_long_edge)
        tensor = _frame_to_float_tensor(frame).to(model_device)
        if (infer_h, infer_w) != (height, width):
            tensor = F.interpolate(
                tensor, size=(infer_h, infer_w), mode="bilinear", align_corners=False
            )
        with torch.inference_mode():
            _, _, matte = self._model(tensor, True)
        if (infer_h, infer_w) != (height, width):
            matte = F.interpolate(matte, size=(height, width), mode="bilinear", align_corners=False)
        alpha = matte[0, 0].detach().cpu().numpy().astype(np.float32)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32, copy=False)
