# Architecture

## Pipeline order

```
input.mp4
  -> probe (ffprobe VideoInfo)
  -> device = choose_device(settings, probe_hardware())
  -> model   = analyzer.router.choose_matting_model(settings, info)
  -> checkpoint verify (model_manager.registry.verify_model; missing ->
     actionable PipelineError, no output file)
  -> background resolve (default_studio generated when the configured
     default asset is missing; other missing backgrounds are an error)
  -> stream: iter_frames (RGB) -> adapter.predict_alpha -> refine_alpha
     -> temporal.stabilize_masks (causal EMA)
     -> lighting.apply_look(frame, bg_frame, stable_alpha, look)
     -> rendering.encoder.encode_frames to a temp mp4 (raw RGB piped to
        ffmpeg libx264, CRF 18, yuv420p; odd sizes padded to even;
        OpenCV mp4v fallback only if libx264 is unavailable, recorded
        in the report fallbacks)
  -> rendering.encoder.encode_output: mux input audio (stream copy) or
     move temp into place
  -> rendering.report.write_report: <output>.mp4.report.json
```

Frames/alphas are streamed one at a time (`zip` of stabilized alphas and
background frames); the whole video is never materialized in memory. The
alpha generator stores the current original/raw/refined frames in shared
state so the compositing loop can write diagnostics for frame 0 and the
mid frame without a second decode pass.

## Modules

| Area | Modules |
|---|---|
| Config/settings | `settings.py`, `config.py` (presets), `config/default.yaml` |
| Hardware/device | `hardware.py` (`choose_device`, `probe_hardware`) |
| Video IO | `video/probe.py`, `video/reader.py` (RGB), `video/writer.py`, `video/audio.py` |
| Model manager | `model_manager/` (registry, checksum, downloader, licences) |
| Matting | `matting/base.py` (`AlphaModel` protocol), `matting/modnet.py` + vendored `_modnet_arch.py`; `segmentation/modnet.py` re-exports it |
| Refinement | `refinement/` (edge-band Gaussian refinement) |
| Temporal | `temporal/` (causal EMA `stabilize_masks`, `mask_variation`) |
| Compositing | `compositing/background.py` (`generate_default_studio`, `iter_background`), `blend.py`, `color_match.py` |
| Lighting | `lighting/` (`LookConfig`, `apply_look`, prompt parser), presets in `config/presets/*.yaml` |
| Rendering | `rendering/pipeline.py`, `rendering/encoder.py`, `rendering/report.py` |
| Quality | `quality/checks.py`, `quality/metrics.py`, `quality/diagnostics.py` |
| Agent/CLI | `agent.py` (`build_look`, `run_job`), `cli.py` (Typer) |

## Model router

`analyzer.router.choose_matting_model` is deterministic: v0.1.0 supports
only MODNet (`modnet`). A configured unknown model raises `ValueError`
rather than silently falling back — ViTMatte-S and SAM2 stay disabled
until their checkpoints are verified and adapters exist. The
scene/subject/background statistics in `analyzer/` are utility APIs not
yet consumed by the pipeline (the router is).

## Frame drift and A/V delta

`expected_frames` is `VideoInfo.frame_count` when known, else
`round(duration_s * fps)`; a processed count differing by more than one
frame adds a `frame count mismatch: processed X of expected Y` warning
to the report (and its JSON). After encoding, `output_duration_s` is the
probed output-container duration and `av_duration_delta_s` — only when
the input has audio — is `output_duration_s - frames_processed / fps`
(positive: container/audio longer than the processed frames; negative:
shorter).

## Temporal stabilization (why EMA, why not optical flow)

`stabilize_masks` applies a causal one-pass EMA in alpha space:
`out_t = (1-strength)*raw_t + strength*out_{t-1}`. On the real Pexels
clip (Task 5, 720×1280@25):

- refined mask variation 0.007884 → 0.006083 at plain strength **0.7**
  (**−22.8%**, passing the ≥20% gate), drift 0.0034;
- at strength 0.5 only −11.6% (fails the gate).
- Follow-up measurement (frames 150–189): plain EMA 0.7 trails moving
  edges badly (error vs raw matte 0.44 at motion pixels — visible as a
  shadow hugging a moving face). The shipped step is therefore
  **motion-adaptive**: per-pixel strength collapses where coverage
  changed sharply, trusting the raw matte at moving edges. At the
  packaged default **0.85** it keeps −25% variation reduction with
  motion-pixel error down to 0.28 (`settings.processing.temporal_strength`);
- an optical-flow prototype measured *worse* (−2.9% / −4.9%), cost more,
  and added a heavy dependency, so `temporal/optical_flow.py` was
  deliberately **not** created (documented absence, YAGNI rule).

Known cost: the adaptive step still smooths static areas at the configured
strength; users can lower it in settings if they prefer zero lag over
flicker suppression.

## OOM policy

From `predict_alpha`: on CUDA OOM the pipeline records a fallback,
halves the adapter's `max_long_edge` (floor 256) and retries the same
frame once; a second OOM reloads the model on CPU and continues.
Fallbacks are listed in the run report.

## Empty-mask guard

Subject fraction per frame = fraction of pixels with stable alpha > 0.5.
If at least half the frames are "empty" (fraction < 0.001) the run
aborts: partial output/temp are deleted, report + diagnostics are still
written, and `PipelineError` names the report path. A
playable-but-empty-subject video is never emitted.

## Diagnostics

Always at least frame 0 and a mid frame under
`<output_stem>_diagnostics/`: `original_frame_<i>.png`,
`raw_mask_<i>.png`, `refined_mask_<i>.png`, `composite_frame_<i>.png`,
`before_after_<i>.png`. With `--diagnostics`, an `alpha_preview.mp4`
(greyscale refined alphas at input fps/size) is added.
