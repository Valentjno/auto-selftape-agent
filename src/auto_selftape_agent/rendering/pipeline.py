"""End-to-end rendering pipeline (Task 8).

Order: probe -> device/model/checkpoint -> background resolution ->
streaming per-frame predict/refine/temporal-stabilize/apply_look ->
temp video -> audio mux -> JSON report + diagnostics.

OOM policy: a CUDA out-of-memory error from ``predict_alpha`` records a
fallback, halves the adapter's ``max_long_edge`` (floor 256) and retries
the same frame once; a second OOM reloads the adapter on CPU and retries
that frame there. An empty-mask run (subject fraction < 0.001 in at least
half the frames) aborts: the partial output is deleted, the report and
diagnostics are still written, and :class:`PipelineError` is raised — a
playable-but-empty-subject video is never left behind.

Frame drift / A/V delta: ``expected_frames`` is ``VideoInfo.frame_count``
when known, else ``round(duration_s * fps)``; a processed count differing
from it by more than one frame records a ``frame count mismatch``
warning. After encoding, ``output_duration_s`` is the probed output
container duration and ``av_duration_delta_s`` (only when the input has
audio) is ``output_duration_s - frames_processed / fps`` — positive
means the container (audio track/mux) is longer than the processed
video frames alone, negative means it is shorter.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from auto_selftape_agent.analyzer.router import choose_matting_model
from auto_selftape_agent.compositing.background import generate_default_studio, iter_background
from auto_selftape_agent.hardware import choose_device, probe_hardware
from auto_selftape_agent.lighting import apply_look
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.model_manager.registry import verify_model
from auto_selftape_agent.quality.checks import subject_fraction
from auto_selftape_agent.quality.diagnostics import save_diagnostics
from auto_selftape_agent.quality.metrics import fractions_to_empty_ratio
from auto_selftape_agent.refinement.alpha import refine_alpha
from auto_selftape_agent.rendering.encoder import encode_frames, encode_output
from auto_selftape_agent.rendering.report import PIPELINE_VERSION, report_path_for, write_report
from auto_selftape_agent.temporal import stabilize_masks
from auto_selftape_agent.video.probe import probe_video
from auto_selftape_agent.video.reader import iter_frames

if TYPE_CHECKING:
    from auto_selftape_agent.settings import Settings

__all__ = ["PipelineError", "RunReport", "run_pipeline"]


class PipelineError(RuntimeError):
    """Raised when a pipeline run cannot produce a valid output."""


@dataclass
class RunReport:
    model: str
    device: str
    input_resolution: tuple[int, int]
    inference_long_edge: int
    fps: float
    duration_s: float
    frames_processed: int
    elapsed_s: float
    fallbacks: list[str]
    warnings: list[str]
    errors: list[str]
    look: LookConfig
    empty_mask_ratio: float
    mask_variation: float
    # Extra JSON context (defaults keep the pinned constructor shape).
    input_path: str = ""
    output_path: str = ""
    background_path: str = ""
    stabilized_mask_variation: float = 0.0
    settings_summary: dict = field(default_factory=dict)
    pipeline_version: str = PIPELINE_VERSION
    # A/V fields (optional; None when not measurable / no input audio).
    # av_duration_delta_s = output_duration_s - frames_processed / fps.
    output_duration_s: float | None = None
    av_duration_delta_s: float | None = None


def _processing(settings):
    proc = getattr(settings, "processing", None)
    return proc if proc is not None else settings


def _setting(settings, group, name, default):
    grp = getattr(settings, group, None)
    if grp is None:
        return default
    if isinstance(grp, dict):
        return grp.get(name, default)
    return getattr(grp, name, default)


def _is_oom(exc: BaseException) -> bool:
    if type(exc).__name__ in {"OutOfMemoryError", "CUDAOutOfMemoryError"}:
        return True
    return "out of memory" in str(exc).lower()


def _default_adapter_factory(settings, device):
    from auto_selftape_agent.matting.modnet import MODNetAdapter

    edge = _setting(settings, "processing", "max_long_edge", 768)
    # v0.1.0 is FP32-only: run_pipeline records a fallback for a non-fp32
    # setting and proceeds here in FP32 rather than passing fp16 through
    # (MODNetAdapter would raise NotImplementedError for it).
    return MODNetAdapter(max_long_edge=int(edge), precision="fp32")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_verify(model_name: str, settings) -> tuple[Path, bool, str]:
    md = _setting(settings, "models", "model_directory", "models")
    try:
        if md and str(md) != "models":
            p = Path(str(md))
            if not p.is_absolute():
                p = _repo_root() / p
            result = verify_model(model_name, models_dir=p)
        else:
            result = verify_model(model_name)
    except Exception as exc:  # registry problems surface as verify failure
        return Path(""), False, str(exc)
    return Path(result.path), result.sha256_ok is True and result.present, result.detail


def run_pipeline(
    input_path: Path,
    output_path: Path,
    settings: "Settings",
    look: LookConfig,
    background: Path,
    *,
    diagnostics: bool = False,
    progress: bool = False,
    adapter_factory=None,
    extra_warnings: list[str] | None = None,
) -> RunReport:
    start = time.perf_counter()
    input_path = Path(input_path)
    output_path = Path(output_path)
    background = Path(background)
    # Guard first (before probe/processing and before any output move):
    # in-place processing would destroy the input / corrupt the mux.
    if input_path.resolve() == output_path.resolve():
        raise PipelineError("input and output paths must differ")
    warnings: list[str] = list(extra_warnings or [])
    fallbacks: list[str] = []
    errors: list[str] = []

    max_long_edge = int(_setting(settings, "processing", "max_long_edge", 768))
    temporal_strength = float(_setting(settings, "processing", "temporal_strength", 0.7))
    preserve_audio = bool(_setting(settings, "processing", "preserve_audio", True))
    precision = str(_setting(settings, "processing", "precision", "fp32") or "fp32")
    if precision != "fp32":
        fallbacks.append(f"precision '{precision}' not supported in v0.1.0; using fp32")

    # --- probe / device / model -------------------------------------------
    try:
        info = probe_video(input_path)
    except Exception as exc:
        raise PipelineError(f"could not probe input video {input_path}: {exc}") from exc

    device = choose_device(settings, probe_hardware())
    try:
        model_name = choose_matting_model(settings, info)
    except Exception as exc:
        raise PipelineError(str(exc)) from exc

    checkpoint, verified, detail = _resolve_verify(model_name, settings)
    if adapter_factory is None and not verified:
        raise PipelineError(
            f"model checkpoint for '{model_name}' is missing or failed verification "
            f"({detail}); run: auto-selftape models download {model_name}"
        )
    if adapter_factory is not None and not verified:
        warnings.append("checkpoint not verified; using injected adapter_factory")

    if not info.has_audio:
        warnings.append("input has no audio track")

    # --- background ---------------------------------------------------------
    if not background.is_file():
        default_asset = str(
            _setting(
                settings, "background", "default_asset", "assets/backgrounds/default_studio.png"
            )
            or ""
        )
        if default_asset and background.name == Path(default_asset).name:
            generate_default_studio(info.width, info.height, background)
        else:
            raise PipelineError(f"background file not found: {background}")
    try:
        bg_iter = iter_background(background, (info.width, info.height), info.fps, info.duration_s)
    except Exception as exc:
        raise PipelineError(f"could not load background {background}: {exc}") from exc

    # --- adapter -------------------------------------------------------------
    factory = adapter_factory or _default_adapter_factory
    try:
        adapter = factory(settings, device)
        adapter.load(checkpoint, device)
    except Exception as exc:
        raise PipelineError(f"could not load model '{model_name}': {exc}") from exc

    current_device = device
    shared: dict = {}
    fractions: list[float] = []
    refined_prev: np.ndarray | None = None
    refined_var_total = 0.0
    refined_var_pairs = 0
    refined_var_pixels = 0
    stable_prev: np.ndarray | None = None
    stable_var_total = 0.0
    stable_var_pairs = 0
    processed = 0
    mask_variation = 0.0
    stabilized_mask_variation = 0.0

    expected_frames = (
        int(info.frame_count)
        if info.frame_count
        else int(round(float(info.duration_s) * float(info.fps)))
    )
    expected = expected_frames or None
    mid_index = (expected_frames // 2) if expected_frames else 0

    diag_dir = output_path.parent / f"{output_path.stem}_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    saved_diag_indices: set[int] = set()
    last_frame_data: dict | None = None

    # Optional alpha-preview writer (greyscale refined alphas). Diagnostics
    # only: this preview stays OpenCV mp4v; the SHIPPED video is H.264 via
    # rendering.encoder.encode_frames (libx264 CRF 18).
    preview_writer = None
    preview_path = diag_dir / "alpha_preview.mp4"
    if diagnostics:
        import cv2

        preview_writer = cv2.VideoWriter(
            str(preview_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(info.fps),
            (info.width, info.height),
        )
        if not preview_writer.isOpened():
            preview_writer = None
            warnings.append("could not open alpha preview writer; skipping alpha_preview.mp4")

    def _predict_with_fallback(frame, frame_index):
        nonlocal current_device
        try:
            return adapter.predict_alpha(frame, current_device)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
        # First OOM: halve inference resolution, retry same frame once.
        old_edge = int(getattr(adapter, "max_long_edge", max_long_edge))
        new_edge = max(256, old_edge // 2)
        fallbacks.append(
            f"CUDA out of memory on frame {frame_index}; halved max_long_edge "
            f"{old_edge} -> {new_edge} and retried"
        )
        try:
            adapter.max_long_edge = new_edge
        except Exception:
            pass
        try:
            return adapter.predict_alpha(frame, current_device)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
        # Second OOM: reload on CPU and continue there.
        fallbacks.append(
            f"CUDA out of memory persisted on frame {frame_index}; reloaded model on CPU"
        )
        adapter.load(checkpoint, "cpu")
        current_device = "cpu"
        return adapter.predict_alpha(frame, current_device)

    def _alpha_generator():
        idx = 0
        for frame in iter_frames(input_path):
            raw = _predict_with_fallback(frame, idx)
            refined = refine_alpha(np.asarray(raw, dtype=np.float32), frame)
            shared["index"] = idx
            shared["frame"] = frame
            shared["raw"] = np.asarray(raw, dtype=np.float32)
            shared["refined"] = refined
            yield refined
            idx += 1

    stabilized_iter = stabilize_masks(_alpha_generator(), strength=temporal_strength)

    progress_bar = None
    if progress:
        from tqdm import tqdm

        progress_bar = tqdm(total=expected, desc="Processing frames", unit="frame")

    def _composite_generator():
        nonlocal processed, refined_prev, refined_var_total, refined_var_pairs
        nonlocal refined_var_pixels, stable_prev, stable_var_total, stable_var_pairs
        nonlocal mask_variation, stabilized_mask_variation, last_frame_data
        idx = 0
        for stable_alpha, bg_frame in zip(stabilized_iter, bg_iter, strict=False):
            original = shared.get("frame")
            raw_alpha = shared.get("raw")
            refined_alpha = shared.get("refined")
            if original is None or refined_alpha is None:
                break
            stable = np.asarray(stable_alpha, dtype=np.float32)
            fractions.append(subject_fraction(stable))
            # Incremental mask variation over REFINED alphas (documented).
            if refined_var_pixels == 0:
                refined_var_pixels = int(refined_alpha.size)
            if refined_prev is not None and refined_alpha.shape == refined_prev.shape:
                refined_var_total += float(
                    np.abs(refined_alpha.astype(np.float64) - refined_prev.astype(np.float64)).sum()
                )
                refined_var_pairs += 1
            # References, not per-frame copies: every stage on this path
            # returns a fresh array and never mutates its inputs in place
            # (reader cvtColor allocates per frame; refine_alpha returns
            # np.where/clip results; stabilize_masks yields copies from a
            # non-mutating EMA step; apply_look/composite build new uint8
            # arrays via astype/clip_round; the encoder only reads bytes).
            # So keeping the previous frame's reference cannot be corrupted
            # by the next frame. Copies are made only at capture indices.
            refined_prev = np.asarray(refined_alpha, dtype=np.float32)
            if stable_prev is not None and stable.shape == stable_prev.shape:
                stable_var_total += float(
                    np.abs(stable.astype(np.float64) - stable_prev.astype(np.float64)).sum()
                )
                stable_var_pairs += 1
            stable_prev = stable

            composite = apply_look(original, bg_frame, stable, look)
            processed += 1
            if idx == 0 or idx == mid_index:
                last_frame_data = {
                    "index": idx,
                    "original": np.asarray(original).copy(),
                    "raw": np.asarray(raw_alpha).copy(),
                    "refined": np.asarray(refined_alpha).copy(),
                    "composite": np.asarray(composite).copy(),
                }
            else:
                # Last-frame reference (no copy): see non-mutation note above.
                last_frame_data = {
                    "index": idx,
                    "original": original,
                    "raw": raw_alpha,
                    "refined": refined_alpha,
                    "composite": composite,
                }
            if idx == 0 or idx == mid_index:
                save_diagnostics(
                    diag_dir,
                    idx,
                    original=original,
                    raw_alpha=raw_alpha,
                    refined_alpha=refined_alpha,
                    composite=composite,
                )
                saved_diag_indices.add(idx)
            if preview_writer is not None:
                import cv2

                grey = np.clip(np.asarray(refined_alpha, dtype=np.float32), 0, 1)
                grey_u8 = np.rint(grey * 255).astype(np.uint8)
                preview_writer.write(cv2.cvtColor(grey_u8, cv2.COLOR_GRAY2BGR))
            if progress_bar is not None:
                progress_bar.update(1)
            idx += 1
            yield composite
        if refined_var_pairs and refined_var_pixels:
            mask_variation = refined_var_total / (refined_var_pairs * refined_var_pixels)
        if stable_var_pairs and refined_var_pixels:
            stabilized_mask_variation = stable_var_total / (stable_var_pairs * refined_var_pixels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.parent / (output_path.name + ".tmp.mp4")
    report = RunReport(
        model=model_name,
        device=device,
        input_resolution=(info.width, info.height),
        inference_long_edge=int(getattr(adapter, "max_long_edge", max_long_edge)),
        fps=float(info.fps),
        duration_s=float(info.duration_s),
        frames_processed=0,
        elapsed_s=0.0,
        fallbacks=fallbacks,
        warnings=warnings,
        errors=errors,
        look=look,
        empty_mask_ratio=0.0,
        mask_variation=0.0,
        input_path=str(input_path),
        output_path=str(output_path),
        background_path=str(background),
        settings_summary={
            "device_cap": str(_setting(settings, "processing", "device", "auto")),
            "max_long_edge": max_long_edge,
            "temporal_strength": temporal_strength,
            "preserve_audio": preserve_audio,
            "precision": precision,
        },
    )

    def _finalize_report():
        report.frames_processed = processed
        report.elapsed_s = time.perf_counter() - start
        report.device = current_device
        report.inference_long_edge = int(getattr(adapter, "max_long_edge", max_long_edge))
        report.empty_mask_ratio = fractions_to_empty_ratio(fractions)
        report.mask_variation = float(mask_variation)
        report.stabilized_mask_variation = float(stabilized_mask_variation)
        report.fallbacks = fallbacks
        report.warnings = warnings
        report.errors = errors
        return report

    def _cleanup_preview():
        if preview_writer is not None:
            preview_writer.release()

    try:
        # Shipped video: H.264 (libx264 CRF 18) via encoder.encode_frames;
        # EncodeResult.fell_back is True only when libx264 is unavailable
        # and the OpenCV mp4v fallback was used instead (recorded in the
        # report fallbacks), and .padded marks odd-size even-padding.
        encode_result = encode_frames(
            _composite_generator(),
            temp_path,
            fps=float(info.fps),
            size=(info.width, info.height),
        )
        if encode_result.fell_back:
            fallbacks.append("libx264 unavailable in ffmpeg; fell back to OpenCV mp4v encode")
        if encode_result.padded:
            fallbacks.append("input dimensions padded to even size for H.264 encoding")
    except Exception as exc:
        _cleanup_preview()
        if progress_bar is not None:
            progress_bar.close()
        # Ensure a second diagnostics frame if we have at least one frame.
        errors.append(str(exc))
        _finalize_report()
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        rpath = report_path_for(output_path)
        write_report(report, rpath)
        raise PipelineError(f"pipeline failed: {exc}; report written to {rpath}") from exc
    finally:
        _cleanup_preview()
        if progress_bar is not None and not progress_bar.disable:
            try:
                progress_bar.close()
            except Exception:
                pass

    # Frame-count drift (before the report is finalised/written, so it
    # lands in both the returned report and the JSON file).
    if expected_frames and abs(processed - expected_frames) > 1:
        warnings.append(
            f"frame count mismatch: processed {processed} of expected {expected_frames}"
        )

    # Guarantee at least frame-0 + a second diagnostics set when >=2 frames.
    if processed >= 2 and len(saved_diag_indices) < 2 and last_frame_data is not None:
        save_diagnostics(
            diag_dir,
            int(last_frame_data["index"]),
            original=last_frame_data["original"],
            raw_alpha=last_frame_data["raw"],
            refined_alpha=last_frame_data["refined"],
            composite=last_frame_data["composite"],
        )
        saved_diag_indices.add(int(last_frame_data["index"]))

    _finalize_report()
    out_report_path = report_path_for(output_path)

    if processed == 0 or report.empty_mask_ratio >= 0.5:
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        errors.append(
            f"empty-mask guard: empty_mask_ratio={report.empty_mask_ratio:.3f} "
            f"after {processed} frames (>= 0.5); aborted"
        )
        report.errors = errors
        write_report(report, out_report_path)
        raise PipelineError(
            f"empty-mask guard aborted the run (empty_mask_ratio="
            f"{report.empty_mask_ratio:.3f}); no output video was written. "
            f"Report and diagnostics written to {out_report_path} and {diag_dir}"
        )

    try:
        encode_output(
            temp_path,
            input_path,
            output_path,
            has_audio=info.has_audio,
            preserve_audio=preserve_audio,
        )
    except Exception as exc:
        errors.append(str(exc))
        report.errors = errors
        _finalize_report()
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        write_report(report, out_report_path)
        raise PipelineError(f"encoding failed: {exc}; report written to {out_report_path}") from exc
    finally:
        temp_path.unlink(missing_ok=True)

    # Probe the finished container for the A/V fields (best effort):
    # av_duration_delta_s = output_duration_s - frames_processed / fps,
    # defined only when the input has audio (see module docstring).
    try:
        report.output_duration_s = float(probe_video(output_path).duration_s)
    except Exception:
        report.output_duration_s = None
    if info.has_audio and report.output_duration_s is not None and float(info.fps) > 0:
        report.av_duration_delta_s = report.output_duration_s - (processed / float(info.fps))
    else:
        report.av_duration_delta_s = None

    _finalize_report()
    write_report(report, out_report_path)
    return report
