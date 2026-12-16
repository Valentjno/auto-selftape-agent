# auto-selftape-agent

![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%E2%80%93%203.12-blue.svg)
![WSL2](https://img.shields.io/badge/Environment-WSL2%20%7C%20Linux-lightgrey.svg)

Local AI-powered background replacement and cinematic relighting for self-tape videos.
Your video never leaves your machine: the person, performance, and audio are preserved
exactly — only the background is replaced and the lighting is graded on top.

![Demo before/after: original footage (left) vs. background replaced with cinematic lighting (right)](assets/demo-before-after.gif)

*Same performance — only the background and lighting change. Generated locally by
`bash scripts/run_demo.sh` from the [Pexels demo clip](https://www.pexels.com/video/video-of-a-man-talking-7415952/)
(not bundled in this repository). Self-tapes are landscape 16:9 — the pipeline is
orientation-agnostic; this demo is a native 4K landscape clip.*

> [!IMPORTANT]
> **Agent-first:** the fastest way to set this up is to hand the prompt in
> [For coding agents](#for-coding-agents-opencode-codex-claude-code-etc) to a coding
> agent (OpenCode, Codex, Claude Code, …). Everything it runs is also documented
> below for running it alone, and every step is re-runnable.

## Examples

Every image below is the **same real 4K frame** (Pexels demo clip
[7415952](https://www.pexels.com/video/video-of-a-man-talking-7415952/), Kampus
Production, [Pexels licence](https://www.pexels.com/license/)) rendered with
different settings only — no code changes, no prompt tricks. High-resolution
panels so the differences are actually visible.

### Before / after

![Before/after at high resolution: original 4K frame next to the same frame with background replaced and cinematic lighting](assets/examples-before-after.jpg)

### Choose your look: one parameter at a time

Same frame, one variable changed per row — pick by eye, then set it with
`auto-selftape light set …` (persistent) or the matching `--prompt` (one run).

**Direction** — where the key light comes from (watch the lit side of the
face, the rim, and where the shadow falls):

![Direction comparison: left, central and right key light at professional intensity 35](assets/examples-direction.jpg)

**Intensity** — `dramatic_intensity` 0 → 100 scales key, shadow, spotlight
and vignette (frontal light, professional base):

![Intensity comparison: frontal light at dramatic intensity 0, 35, 70 and 100](assets/examples-intensity.jpg)

**Presets** — `natural`, `professional`, `cinematic`, `dramatic`, `audition`
(each at its own base values, left key):

![Preset comparison: natural, professional, cinematic, dramatic and audition presets on the same frame](assets/examples-presets.jpg)

**Warmth** — colour temperature: warm 3200 K, neutral 5600 K, cool 8000 K
(frontal, professional base):

![Warmth comparison: warm 3200K, neutral 5600K and cool 8000K colour temperatures](assets/examples-warmth.jpg)

Try it yourself: `auto-selftape light set --direction center --intensity 85`,
then `auto-selftape light show`.

### Default backgrounds: grey vs cream

![Same frame composited over the shipped grey default background and the cream default background](assets/examples-backgrounds.jpg)

The two shipped procedural defaults (`assets/backgrounds/default_studio_grey.png`,
`default_studio_cream.png` at 1920×1080) — regenerated at native resolution
(including 4K) when the pipeline creates `default_studio.png`.

## For coding agents (OpenCode, Codex, Claude Code, etc.)

Copy everything in this block and paste it into your coding agent, opened at the
repository root:

```text
You are working in a fresh checkout of auto-selftape-agent (local AI background
replacement for self-tape videos, WSL2-first). Set it up and prove it works
end-to-end. Do not edit application code unless a verification step below fails
because of a real bug — and report any fix you make.

1. Verify the environment: WSL2 + Ubuntu 24.04, Python 3.11–3.12, ffmpeg and
   ffprobe on PATH, and an NVIDIA GPU via the Windows host driver. Never install
   a Linux NVIDIA driver inside WSL.
2. Run `bash scripts/install_wsl.sh`, activate with `source .venv/bin/activate`,
   then run `auto-selftape doctor` and show me the full report. If something is
   missing, fix the environment — do not hide it by editing code.
3. Download and verify the model: `auto-selftape models download modnet`, then
   `auto-selftape models verify` and `auto-selftape models licenses`. Never invent
   checkpoint URLs or hashes; model weights stay out of Git.
4. Run `bash scripts/verify.sh`. Doctor, lint, and the full test suite must pass.
5. Prepare the demo input with `bash scripts/download_demo.sh` and follow its
   guidance (the Pexels demo video is downloaded manually by the user into
   examples/input/ — never scrape it or bundle it in the repo). If the file is
   already there, continue.
6. Run `bash scripts/run_demo.sh`. Confirm outputs/demo/result.mp4 is a playable
   H.264 video, and show me outputs/demo/report.json (device, model,
   empty-mask ratio, warnings, fallbacks).
7. Report back: the doctor summary, test result, demo result (frames processed,
   elapsed time, warnings/fallbacks), and anything you fixed. Do not claim
   success for steps you did not actually run.
```

With OpenCode, the same prompt runs non-interactively from the repository root:

```bash
opencode run "Paste the prompt above here"
# add --auto to auto-approve permission prompts OpenCode does not deny
```

With Codex, Claude Code, or any other coding agent, paste the prompt block into
an interactive session opened at the repository root. The agent needs shell
access to run the scripts above.

What you should get: a working `.venv`, a verified MODNet checkpoint in
`models/`, a passing test suite, and `outputs/demo/` containing `result.mp4`,
`before_after.png`, `alpha_preview.mp4`, `report.json`, and `diagnostics/`.

## Features

- Automatic background replacement with a professional studio background
  (`default_studio`), or your own image/video background — changeable persistently
  in Settings.
- Hair-aware portrait matting (MODNet) with alpha refinement and temporal
  stabilization (no flicker), preserving the original person exactly — nothing
  is regenerated.
- Procedural cinematic lighting: key/fill/rim light, cast shadow, spotlight,
  vignette, colour temperature, and colour matching — driven by presets or a
  natural-language prompt.
- Original audio preserved; output encoded as H.264 (CRF 18) with MP4V fallback.
- Fully local processing on GPU (CUDA) with CPU fallback and automatic
  out-of-memory recovery. Every run writes a JSON report and diagnostics.
- One CLI (`auto-selftape`) plus a Python agent API; no web service required,
  no telemetry, no uploads.

## Requirements

Honest minimums, measured on the reference machine (RTX 3060 Laptop 6 GB, 12 GB RAM) —
not marketing numbers:

| Requirement | Honest minimum | Reality check |
|---|---|---|
| Windows 11 + WSL2 | Required, Ubuntu 24.04 LTS | The only supported host path — native Windows/macOS are not supported ([Windows setup](docs/WINDOWS_SETUP.md)) |
| Python | `>=3.11, <3.13` | 3.11 and 3.12 are CI-tested |
| FFmpeg + ffprobe | On PATH | The installer checks; a missing `ffprobe` produces a clear, actionable error |
| CPU | Any modern x86_64 (AVX2 helps) | CPU-only measured at **1.5 fps @ 720p** — a 1-minute clip takes ~17 minutes |
| RAM | 8 GB recommended | App peak RSS measured ~0.9 GB; WSL + OS need the rest, 4 GB will swap |
| GPU | Optional | NVIDIA 6 GB recommended: ~4.6 fps vs 1.5 fps on CPU — the pipeline is lighting-bound, so expect roughly 3×, not 10× |
| Disk | ≥ 8 GB free | Measured: `.venv` 5.3 GB (CUDA PyTorch) + 26 MB model + ~20 MB of output per minute of 720p video |

> [!WARNING]
> Install the NVIDIA driver **on Windows only**. WSL uses the Windows driver
> through NVIDIA's WSL support — never install a Linux NVIDIA driver inside WSL.

## Installation

Everything below is idempotent: re-running a step is safe and will not duplicate
or corrupt state.

```bash
git clone https://github.com/valentjno/auto-selftape-agent.git
cd auto-selftape-agent

bash scripts/install_wsl.sh     # creates .venv, installs a CUDA-compatible PyTorch, runs doctor
source .venv/bin/activate

auto-selftape doctor            # hardware/environment report (writes no files)
```

See [INSTALLATION_WSL.md](docs/INSTALLATION_WSL.md) for details, manual setup,
and troubleshooting. Reference: [Microsoft — Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install),
[Ubuntu on WSL](https://ubuntu.com/wsl/docs/latest/howto/install-ubuntu-wsl2/),
[NVIDIA — CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/),
[PyTorch — Get Started](https://pytorch.org/get-started/locally/),
[FFmpeg downloads](https://ffmpeg.org/download.html).

### GPU setup

```bash
nvidia-smi   # must list your GPU inside WSL
```

Then confirm CUDA from Python:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected: `True` and your GPU's name. No CUDA? The pipeline falls back to CPU —
see [PERFORMANCE.md](docs/PERFORMANCE.md) for measured throughput expectations.

## Models

Model weights are **not** in this repository. They are downloaded locally,
checksum-verified (SHA-256) before use, and recorded with their licence:

```bash
auto-selftape models list               # registry: MODNet (enabled), ViTMatte-S / SAM 2 (optional, disabled)
auto-selftape models download           # all enabled + verified models (or: models download modnet)
auto-selftape models verify             # presence + SHA-256 check
auto-selftape models licenses           # licence + source per model
```

> [!NOTE]
> `models download` is re-runnable: an already-verified checkpoint is kept
> as-is. See [MODELS.md](docs/MODELS.md) and [MODEL_LICENSES.md](docs/MODEL_LICENSES.md).

## Quick start (run it alone)

### Demo

The demo uses a free-to-use Pexels stock clip — “Video of a Man Talking” by
Kampus Production (**© Kampus Production**, licensed under the
[Pexels Licence](https://www.pexels.com/license/): free personal/commercial use
and modification, attribution not required — credited here anyway; the file
itself is **not** redistributed, you download it below), native
**3840×2160 @ 25 fps landscape** (the self-tape format). Per the
[Pexels licence](https://www.pexels.com/license/), the MP4 is **not** bundled in
this repo — you download it once, manually, from the official page:

```bash
bash scripts/download_demo.sh   # prints the official URL and exact target path: examples/input/
# download the video from the page it opens, then place the file in examples/input/

bash scripts/run_demo.sh        # doctor → model check → demo → outputs/demo/
```

Expected outputs in `outputs/demo/`: `result.mp4` (background replaced,
cinematic look, diagnostics on), `original.mp4`, `before_after.png`,
`alpha_preview.mp4`, `report.json`, and `diagnostics/` frame/mask previews.
The demo clip has no audio track, so the report correctly warns about that;
audio preservation is covered by the test suite's sine-tone fixtures. At
native 4K the full ~10 s demo is a ~10-minute-class render on the reference
GPU — trim the input to a few seconds with ffmpeg for a quick first check
(measured excerpt: [PERFORMANCE.md](docs/PERFORMANCE.md)).
See [DEMO.md](docs/DEMO.md) and [examples/README.md](examples/README.md).

### Your own video

```bash
# Defaults: default_studio background + professional look, settings unchanged
auto-selftape run --input input.mp4 --output output.mp4

# Custom background (image or video), cinematic look, stronger intensity
auto-selftape run --input input.mp4 --output output.mp4 \
  --background /path/to/studio.png --preset cinematic --intensity 60

# Natural-language look (deterministic parser → validated config, never generative)
auto-selftape run --input input.mp4 --output output.mp4 \
  --prompt "Soft key light from the left, warm rim light, dramatic intensity 70"
```

Every run prints progress and writes `<output>.report.json` next to the video
plus a `<output>_diagnostics/` folder (frame 0 + mid-frame previews). Add
`--diagnostics` to also keep an alpha-preview video.

### From Python

```python
from auto_selftape_agent.agent import run_job

report = run_job(
    "input.mp4",
    "output.mp4",
    prompt="Cinematic look, warm rim light from the left, intensity 60",
)
print(report.device, report.frames_processed, report.warnings)
```

## Backgrounds and settings

By default the original background is always replaced with `default_studio`
(a procedurally generated dark charcoal textured studio, regenerated on demand
at your video's native resolution — 4K included). Two ready-made 1920×1080
procedural variants ship in `assets/backgrounds/` (`default_studio_grey.png`
and the warm `default_studio_cream.png`); a user file at
`assets/backgrounds/default_studio.png` (git-ignored) overrides the generated
default locally. Persistent
settings live in `config/user_settings.yaml` (created from
`config/user_settings.example.yaml`); per-run CLI flags override them for one
run only and never rewrite the file:

```bash
auto-selftape settings show
auto-selftape settings set background.default_asset /path/to/my-studio.png
auto-selftape settings set look.preset cinematic
auto-selftape run --input input.mp4 --output output.mp4   # uses your settings
auto-selftape settings reset                             # back to packaged defaults
```

Full key list and semantics: [SETTINGS.md](docs/SETTINGS.md).

## Lighting presets and prompt looks

| Preset | Intensity | Look |
|---|---|---|
| `professional` (default) | 35 | sober studio, soft light |
| `natural` | 10 | neutral, realistic integration |
| `cinematic` | 60 | contrast and depth, warm rim |
| `dramatic` | 85 | directional light, strong shadows |
| `audition` | 20 | clean background, natural light |

### Change the light in seconds — no code changes

| You want | Persistent (human, saved) | This run only | Agent / Python |
|---|---|---|---|
| Light from the left | `auto-selftape light set --direction left` | `--prompt "key light from the left"` | `build_look(prompt="key light from the left")` |
| Central light | `auto-selftape light set --direction center` | `--prompt "center light"` | `build_look(prompt="luce centrale")` |
| More dramatic | `auto-selftape light set --intensity 85` | `--intensity 85` | `build_look(prompt="very dramatic, intensity 85")` |
| Warmer light | `auto-selftape light set --kelvin 4200` | `--prompt "warm light"` | `build_look(prompt="warm light")` |
| Swap base preset | `auto-selftape light set --preset cinematic` | `--preset cinematic` | `build_look(preset="cinematic")` |

`auto-selftape light show` prints the current look. Persistent changes go to
`config/user_settings.yaml` and apply to every later run; per-run flags and
prompts never rewrite that file.

Prompts such as *“Crea un look cinematografico professionale. Luce principale
morbida da sinistra. Rim light calda e molto discreta. Intensità drammatica:
60%. Non modificare la performance."* are parsed deterministically (EN/ES/IT)
into a validated look configuration — the person is never regenerated.
Rule table and examples: [PROMPT_GUIDE.md](docs/PROMPT_GUIDE.md) ·
parameters/formulas: [LIGHTING_SYSTEM.md](docs/LIGHTING_SYSTEM.md).

## CLI reference

```text
auto-selftape doctor                                   # environment report
auto-selftape models list|download [name]|verify|licenses
auto-selftape settings show|set <key> <value>|reset
auto-selftape run --input IN --output OUT [--background P] [--preset NAME]
                [--intensity 0-100] [--prompt TEXT] [--settings-file P] [--diagnostics]
auto-selftape demo                                     # staged demo under outputs/demo/
auto-selftape benchmark [--frames N]                   # measured throughput table
```

`models` and `settings` commands accept `--settings-file` to use a non-default
settings file. Run `auto-selftape <command> --help` for exact flags.

## How it works

![Pipeline flowchart: input frame, alpha matte, refined and stabilized alpha, composite over the default studio background, final cinematic look](assets/pipeline-flowchart.png)

*Every panel is the same real demo frame after that stage — input → MODNet alpha
matte → refined + temporally stabilized alpha → composite over `default_studio` →
final look (native 4K landscape frame, like real self-tapes). The shipped video is then H.264-encoded
with the original audio muxed back, and a JSON report is written next to it.*

Safety rails are built in: one heavy model in VRAM at a time, CUDA OOM halving
then CPU reload (recorded in the report), and an empty-mask guard that aborts
instead of emitting an empty-subject video. Architecture and decisions:
[ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Performance

Measured on the reference machine (RTX 3060 Laptop, 6 GB): MODNet inference
≈ 38 ms/frame; full pipeline ≈ 4.6 fps on the 720×1280 demo (112.7 s for
523 frames) and ≈ 3.8 fps on the 60-frame benchmark — lighting-bound, not
real-time, and honestly reported as such. Details and reproduction commands:
[PERFORMANCE.md](docs/PERFORMANCE.md).

## Verify everything works

One re-runnable command — doctor report, lint, and the full test suite
(262 tests; GPU/demo-dependent integration tests skip cleanly when their
inputs are absent):

```bash
bash scripts/verify.sh    # or: make verify
```

## Project structure

```text
auto-selftape-agent/
├── src/auto_selftape_agent/   # CLI, agent API, pipeline, lighting, model manager
├── config/presets/            # natural / professional / cinematic / dramatic / audition
├── models/registry.yaml       # model sources, versions, SHA-256, licences (weights not in Git)
├── scripts/                   # install_wsl.sh · doctor.sh · verify.sh · run_demo.sh · …
├── examples/                  # demo.yaml + manual-download instructions (no bundled video)
├── benchmarks/                # measured-performance scripts
├── tests/                     # unit + integration (fixtures generated at test time)
└── docs/                      # architecture, installation, models, settings, privacy, …
```

## Troubleshooting

- **`ffprobe` missing** — install the `ffmpeg` package (it provides both
  `ffmpeg` and `ffprobe`); `doctor` shows exactly what is found/missing.
- **Checkpoint missing** — run `auto-selftape models download`; the pipeline
  refuses to start with an unverified model rather than guessing.
- **CUDA out of memory** — automatic: resolution is halved once, then the model
  reloads on CPU; the fallback is recorded in the report.
- **Empty-mask abort** — no playable output is left behind; check the report
  JSON and diagnostics previews for the failing frames.

More: [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Privacy

Processing is fully local: videos are never uploaded, there is no telemetry,
and models/videos you download stay on your machine. Details:
[PRIVACY.md](docs/PRIVACY.md).

## Roadmap

- Optional ViTMatte-S refinement and SAM 2 tracking (registry placeholders are
  ready; enabled only after per-model verification).
- Web UI on top of the same engine (the CLI/agent API already expose everything it needs).

## References

- MODNet — [upstream repository](https://github.com/ZHKKKe/MODNet) (architecture vendored with attribution; checkpoint verified from the official source — see `models/registry.yaml`)
- Background Matting V2 (alternative, clean-plate only) — [repository](https://github.com/PeterL1n/BackgroundMattingV2)
- ViTMatte (optional, disabled) — [repository](https://github.com/hustvl/ViTMatte) ·
  SAM 2 (optional, disabled) — [repository](https://github.com/facebookresearch/sam2)
- Demo video (not bundled) — © Kampus Production, [“Video of a Man Talking”, Pexels 7415952](https://www.pexels.com/video/video-of-a-man-talking-7415952/) (3840×2160), used under the [Pexels Licence](https://www.pexels.com/license/) (free use and modification for personal/commercial purposes; attribution appreciated, not required; no standalone redistribution — [Terms of Service §5–6](https://www.pexels.com/terms-of-service)). Only small derived previews of a processed test excerpt appear in this README. **Removal on request:** if you are the rights holder and want any preview material removed, open an [issue](https://github.com/Valentjno/auto-selftape-agent/issues) — it will be taken down promptly.
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) ·
  [Creative Commons BY 4.0](https://creativecommons.org/licenses/by/4.0/) (documentation)
- [FFmpeg](https://ffmpeg.org/) · [PyTorch](https://pytorch.org/get-started/locally/) ·
  [Typer](https://typer.tiangolo.com/) · [Pydantic](https://docs.pydantic.dev/)
- [Microsoft WSL documentation](https://learn.microsoft.com/en-us/windows/wsl/install) ·
  [Ubuntu on WSL2](https://ubuntu.com/wsl/docs/latest/howto/install-ubuntu-wsl2/) ·
  [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

Code: Apache-2.0 — see [LICENSE](LICENSE). Documentation: CC BY 4.0. External models and demo assets keep their own licences — see [MODEL_LICENSES.md](docs/MODEL_LICENSES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Development rules: [CONTRIBUTING.md](CONTRIBUTING.md) · changes: [CHANGELOG.md](CHANGELOG.md) · security: [SECURITY.md](SECURITY.md).
