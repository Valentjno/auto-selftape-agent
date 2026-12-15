# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

First working release: complete local pipeline from self-tape MP4 to
background-replaced, relit MP4 with audio preserved and a JSON run
report.

### Added

- WSL2-first scaffold: `scripts/install_wsl.sh`, `auto-selftape doctor`
  hardware report, settings system (`config/default.yaml`,
  `settings show/set/reset`), preset loading.
- Video IO: ffprobe-based probing, RGB frame iteration, mp4 writing,
  ffmpeg stream-copy audio muxing.
- Model manager: registry (`models/registry.yaml`) with SHA-256
  verification, `models list/download/verify/licenses`; verified MODNet
  photographic-portrait checkpoint (Apache-2.0).
- MODNet matting adapter (vendored upstream architecture), edge-band
  alpha refinement, causal EMA temporal stabilization (default strength
  0.7, measured −22.8% mask variation on the real demo clip).
- Compositing: deterministic `default_studio` generator, image/video
  backgrounds with cover fit, exact alpha compositing.
- Procedural lighting (`LookConfig`, `apply_look`): key/fill/rim,
  cast shadow, spotlight, vignette, kelvin gains, colour match;
  five presets (`natural`, `professional`, `cinematic`, `dramatic`,
  `audition`).
- Deterministic natural-language prompt parser (`prompt → LookConfig`,
  EN/IT/ES fragments) with warnings, never generative.
- End-to-end pipeline: streaming predict/refine/stabilize/look,
  CUDA-OOM fallback (halve resolution → CPU), empty-mask abort guard,
  diagnostics PNGs + alpha preview, audio preservation, run report JSON.
- CLI: `run`, `demo`, `benchmark` alongside `doctor`, `models`,
  `settings`.
- Demo workflow (`examples/demo.yaml`, `scripts/run_demo.sh`) using a
  manually downloaded Pexels clip (never bundled/scraped), benchmarks
  (`benchmarks/`, `auto-selftape benchmark`), CI workflows
  (tests on Python 3.11/3.12, ruff lint).
- Documentation set: architecture, installation (WSL/Windows), models
  and licences, settings, lighting, prompt guide, performance,
  troubleshooting, privacy, demo; `README.md` + `README.it.md`.

### Known limitations

- MODNet is the only matting model; ViTMatte-S/SAM2 are disabled
  placeholders pending checkpoint verification.
- FP32 only (fp16 not implemented); CPU fallback is slow.
- Demo input and model weights are not bundled (licence/size) —
  see `docs/DEMO.md` and `docs/MODELS.md`.
