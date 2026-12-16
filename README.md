# auto-selftape-agent

Local AI-powered background replacement and cinematic relighting for
self-tape videos — fully local, WSL2-first, no uploads, no telemetry.

Replace your room background with a professional studio (or any
image/video), keep your original performance and audio untouched, and
grade the shot with deterministic procedural lighting — or just describe
the look in words ("warm rim light from the right").

## Features

- Portrait matting with MODNet (verified checkpoint, SHA-256 checked),
  edge refinement and causal temporal stabilization (no flicker).
- Procedural `default_studio` background generated automatically, or any
  custom image/video background (cover-fit).
- Cinematic relighting: key/fill/rim light, cast shadow, spotlight,
  vignette, colour temperature — subject pixels are never generatively
  altered.
- Natural-language looks: `--prompt` maps words to a validated
  `LookConfig` (no LLM involved).
- Audio preserved by stream copy; JSON run report + diagnostics PNGs for
  every run, plus an alpha-preview video in diagnostics/demo runs
  (`--diagnostics`).
- CUDA with an automatic OOM fallback (halve inference size → CPU), and
  an empty-mask guard that refuses to emit an empty-subject video.

## Screenshots / Demo

Demo outputs are generated locally (no screenshots are bundled in git):

```bash
bash scripts/run_demo.sh   # see docs/DEMO.md
```

Then inspect `outputs/demo/before_after.png` (original | result,
mid-frame) and play `outputs/demo/result.mp4` / `alpha_preview.mp4`.
The demo input is a Pexels clip you download manually — see
`examples/README.md` (never bundled, never scraped).

## How It Works

```
probe -> device/model/checkpoint -> predict (MODNet) -> refine
      -> temporal EMA stabilize -> apply_look (composite + grade)
      -> encode H.264 (libx264 CRF 18; OpenCV mp4v only as a reported
         fallback, and for the diagnostics-only alpha preview)
      -> mux audio -> report + diagnostics
```

Details: `docs/ARCHITECTURE.md` (including why EMA won over optical
flow: −22.8% mask variation on the real clip at strength 0.7).

## Requirements

- Windows 11 host with NVIDIA driver **on Windows only** (+ WSL2), or a
  plain Linux machine. CPU fallback works (slowly).
- Python 3.11–3.12, ffmpeg/ffprobe on PATH.
- ~6 GB VRAM is comfortable: measured peak VRAM for inference is 219 MB.

## WSL2 Installation

```bash
bash scripts/install_wsl.sh
source .venv/bin/activate
auto-selftape doctor
```

See `docs/INSTALLATION_WSL.md` and `docs/WINDOWS_SETUP.md`.

## GPU Setup

```bash
auto-selftape doctor   # expect CUDA available True + your GPU named
```

No Linux driver is ever installed inside WSL by our scripts.

## Download Models

```bash
auto-selftape models download modnet
auto-selftape models verify
```

Weights are never in git; every download is SHA-256 verified against
`models/registry.yaml`. Licences: `docs/MODEL_LICENSES.md`.

## Quick Start

```bash
auto-selftape run --input input.mp4 --output output.mp4
auto-selftape run --input input.mp4 --output output.mp4 \
  --preset cinematic --background assets/backgrounds/default_studio.png
auto-selftape run --input input.mp4 --output output.mp4 \
  --prompt "warm rim light from the right, soft key light" --intensity 35
```

Per-run overrides never modify your settings file. Success prints the
output path, report path and device/model; failures exit 1 with a clean
`Error: ...` (no traceback).

## Background Settings

Default background is the generated `default_studio.png` (created
automatically at your video's resolution when missing). Any image or
video can be passed with `--background PATH`; set a persistent default
via `settings set background.default_asset PATH`.

## Lighting Presets

`natural`, `professional` (default), `cinematic` (demo), `dramatic`,
`audition` — see `docs/LIGHTING_SYSTEM.md` for every parameter.

## Prompt-Based Look

`--prompt` understands presets, direction, warmth, key/fill/rim/shadow
words and intensity phrases in English (plus Italian/Spanish fragments),
deterministically. Full rule table: `docs/PROMPT_GUIDE.md`.
`--intensity` (0–100) overrides after the prompt.

## CLI Reference

```bash
auto-selftape doctor
auto-selftape models list|download [NAME]|verify [NAME]|licenses
auto-selftape settings show|set KEY VALUE|reset [--settings-file PATH]
auto-selftape run --input IN --output OUT [--background P] [--preset NAME]
                  [--intensity 0-100] [--prompt TEXT] [--settings-file P]
                  [--diagnostics]
auto-selftape demo [--input P]
auto-selftape benchmark [--input P] [--frames N]   # default 60
```

## Performance Notes

Measured on an RTX 3060 Laptop 6 GB: MODNet ≈ 38 ms/frame (219 MB peak
VRAM); full pipeline ≈ 4.6 fps at 720×1280 (lighting-bound, not
model-bound). Honest numbers and reproduction commands:
`docs/PERFORMANCE.md`.

## Model Licenses

MODNet code + checkpoint: Apache-2.0 (upstream ZHKKKe/MODNet).
ViTMatte-S/SAM2 are disabled placeholders pending verification.
See `docs/MODEL_LICENSES.md` and `THIRD_PARTY_NOTICES.md`.

## Privacy

Fully local: no uploads, no telemetry. Only network use is the explicit
model download. See `docs/PRIVACY.md`.

## Troubleshooting

See `docs/TROUBLESHOOTING.md` (ffprobe, OOM fallback, checkpoint,
empty-mask abort, Drive downloads, no-audio warning).

## Roadmap

- Optional ViTMatte-S refinement / SAM2 tracking once checkpoints are
  verified and adapters exist.
- FP16 inference once separately tested.
- A Web UI driving the same engine (future).

## Contributing

See `CONTRIBUTING.md` (venv, pytest, ruff; never commit media or
checkpoints). Please follow the `CODE_OF_CONDUCT.md`;
see `SECURITY.md` for vulnerability reporting.

## License

Code: Apache-2.0 (`LICENSE`). Models and demo media keep their own
licences (see above) and are not distributed in this repository.

---

Clone (placeholder until the remote exists):
`git clone https://github.com/YOUR_USERNAME/auto-selftape-agent.git`
