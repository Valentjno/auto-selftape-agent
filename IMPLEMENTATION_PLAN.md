# auto-selftape-agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `auto-selftape-agent`, an open-source, local-first CLI that replaces the background of a self-tape video with a professional studio background (default `default_studio`, changeable in persistent Settings), applies procedural cinematic lighting, preserves the original person/performance and audio, and emits a JSON quality report — runnable end-to-end from a fresh clone on WSL2.

**Architecture:** A model-independent pipeline of small modules with explicit interfaces: video probe/IO → scene analysis → segmentation/matting adapters (alpha matte 0..1) → alpha refinement → temporal stabilization → alpha compositing over image/video backgrounds → procedural lighting/shadows → encoding with original audio muxed back → QC + JSON report. A registry-based Model Manager downloads/verifies checkpoints separately (weights never in Git). Configuration is validated Pydantic models; natural-language prompts are parsed into a validated `LookConfig`, never passed to a generative model. The CLI is the only v0.1.0 entrypoint; a Python Agent API wraps the same engine. OpenCode/agents and a future Web UI are clients, not dependencies.

**Tech Stack:** Python `>=3.11,<3.13` · PyTorch/TorchVision (CUDA build chosen by `install_wsl.sh`, never a fixed arbitrary CUDA pin) · OpenCV · NumPy · Pillow · FFmpeg/ffprobe (system executables) · PyYAML · Pydantic v2 · Typer · Rich · tqdm · httpx · pytest · Ruff · GitHub Actions.

**Spec:** ChatGPT shared conversation <https://chatgpt.com/share/6b21b945-2c90-83ed-8808-346aba5d1581> — esp. §1 product spec, §2 pipeline/modules, §3 models, §4 lighting, §5 settings, §6 repository structure, §9 Model Manager, §10 CLI, §11 demo, §13 licenses, §14 tests/acceptance, §15 phased work, §16 build instructions. This plan is the executable form of§§14–16. It lives at the repository root as `IMPLEMENTATION_PLAN.md` per the spec's explicit recommendation (overrides the default `docs/superpowers/plans/` location).

## Global Constraints

- Environment: Windows 11 host + WSL2 + Ubuntu 24.04 LTS. The NVIDIA driver is installed **on Windows only** and exposed to WSL; **never install a Linux NVIDIA driver inside WSL** and never overwrite existing CUDA configuration.
- Code, models, and temp frames live in the Linux filesystem (`~/projects/auto-selftape-agent/`); do not process temp frames under `/mnt/c/` (copy final output there only if the user asks).
- Processing is 100% local. No cloud video service. No upload of user video anywhere.
- **Never generative-alter the person:** no face/body/clothes/expression/movement regeneration. Compositing uses original subject pixels; only documented, disable-able edge corrections allowed.
- Default operation: automatic replacement with `default_studio` (`assets/backgrounds/default_studio.png`, procedurally generated original asset: warm-grey studio wall, soft centre light, no text/logos/objects). Settings can select another image/video background, set it as default, or restore `default_studio`.
- Support arbitrary original backgrounds: white, grey, coloured, dark, textured, cluttered, unevenly lit. Never assume a white/uniform source background.
- Quality priority order: (1) subject/performance preservation, (2) hair/edge quality, (3) temporal mask stability, (4) credible subject/background integration, (5) adjustable lighting/shadows, (6) speed. Do not optimise for real-time before quality is validated; never promise real-time — measure with benchmarks.
- GPU profile is a 6 GB card: one heavy model loaded at a time, batch size 1, initial inference long edge 512–768 px, FP32 first (FP16 only after quality/stability tests), CPU fallback where supported, automatic CUDA-OOM handling (free memory → retry lower resolution → CPU), and the mode actually used recorded in the report.
- Models: MODNet = primary candidate; ViTMatte-S = optional refinement (needs trimap, not a tracker); SAM 2.1 Hiera Tiny = optional tracking/repair; Background Matting V2 = alternative only with a valid clean plate. **Never invent checkpoint URLs or SHA-256 hashes:** `models/registry.yaml` ships with `url: DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE` / `sha256: null` until Task 3 verifies the official source, and must say so if integrity is unverified. Weights are never committed to Git.
- Lighting is procedural/non-generative with validated Pydantic config: `dramatic_intensity` 0–100; `key_light_strength`, `fill_light_strength`, `rim_light_strength`, `shadow_opacity`, `spotlight_strength`, `vignette_strength`, `background_blur`, `subject_color_match` 0–1; `shadow_blur` in px; `color_temperature_kelvin` in K; `light_direction` ∈ {left, right, frontal, high}. Prompts → validated `LookConfig` only.
- Presets to ship: `natural`, `professional` (**initial default**), `cinematic`, `dramatic`, `audition`. Demo uses `cinematic`.
- Persistent settings file: `config/user_settings.yaml` (created from `config/user_settings.example.yaml`); per-run CLI overrides never rewrite it unless `settings set` is used.
- Audio: preserve original audio; preserve resolution/fps/duration unless explicitly converted. Report any audio/video duration mismatch.
- Demo video: Pexels “Man Sitting while Talking” by Tima Miroshnichenko, <https://www.pexels.com/video/man-sitting-while-talking-4994144/>. The MP4 is **never bundled** in the repo (Pexels forbids redistribution as stock); `download_demo.sh` guides the user to download it from the official page into `examples/input/` (git-ignored). No scraping or download-bypass.
- Licences: project code Apache-2.0; documentation CC BY 4.0; each model/checkpoint under its original licence (register in `docs/MODEL_LICENSES.md` + `THIRD_PARTY_NOTICES.md`); never claim “all models Apache-2.0” because the repo code is.
- **Actual development machine (verified, deviates from spec assumptions — user-approved adaptation):** WSL2, Ubuntu 24.04.5 LTS, **NVIDIA RTX 3060 Laptop GPU, 6144 MiB** (spec reference was RTX 2060 6 GB — the 6 GB constraints above still apply), **Python 3.12.9** (spec targeted 3.11 → this plan targets `>=3.11,<3.13` and CI-tests 3.11+3.12), PyTorch 2.6.0+cu124 already installed with CUDA available, FFmpeg present. `install_wsl.sh` must work on a machine without PyTorch too; it must not blindly reinstall over a working CUDA PyTorch.
- Implementation discipline: work phase by phase; before a phase, inspect the repo and state the plan; after it, run tests + lint + relevant integration checks, fix failures, update docs. No empty placeholder modules claimed to work. If a checkpoint/dependency cannot be verified, document the blocker — do not pretend it works. Do not claim “complete” without a test.

## Review Focus

The five failure/input classes most likely to bite, and the task that owns a test for each:

1. **Dark clothes on dark background / light clothes on light background** → mask holes, missing limbs, empty-mask frames. Expect: pipeline never silently emits an all-zero alpha; report flags frames with empty/degenerate masks. Owned by Task 4 (integration fixtures) + Task 8 (QC metrics: % empty-mask frames).
2. **Curly/moving hair, flyaway strands, fast head/hand motion** → halos, chewed edges, temporal flicker. Expect: alpha preview exported for inspection; mask-variation metric recorded per run. Owned by Task 4 (hair-aware alpha preview) + Task 5 (flicker test).
3. **No audio track, or variable frame rate input** → broken mux, A/V desync, wrong duration. Expect: output duration preserved within one frame period; missing audio reported as a warning, not an error; VFR normalised to a constant output fps taken from ffprobe avg fps. Owned by Task 2 tests + Task 8 report fields.
4. **CUDA OOM on the 6 GB GPU** (a second heavy lib accidentally loaded) → crash mid-render. Expect: catch OOM, free cache, retry at lower long-edge, then CPU if supported; report records device/resolution actually used. Owned by Task 1 (`hardware.py` fallback policy) + Task 8 pipeline errorpath test with a forced tiny-memory stub.
5. **Custom background that is a video, or a different resolution/aspect than the input** → stretch/crash/wrong fit. Expect: `fit: cover` centre-crop like CSS, background video resampled to input fps and looped/trimmed to input duration, audio always from the *input* only. Owned by Task 6 tests.
6. (Also watched) **Unverified/missing checkpoint** → expect `doctor`/`models verify` to fail with an actionable message and `models download` to refuse `url: null` entries instead of guessing. Owned by Task 3 tests.

## File Map (from spec §6, condensed to what each task creates)

```
auto-selftape-agent/
├── README.md  IMPLEMENTATION_PLAN.md  LICENSE  CONTRIBUTING.md
│   CODE_OF_CONDUCT.md  SECURITY.md  CHANGELOG.md  THIRD_PARTY_NOTICES.md
├── pyproject.toml  Makefile  .gitignore  .editorconfig
├── config/  default.yaml  user_settings.example.yaml
│   └── presets/ natural.yaml professional.yaml cinematic.yaml dramatic.yaml audition.yaml
├── assets/backgrounds/README.md  assets/generated/.gitkeep
├── models/  README.md  registry.yaml  .gitkeep
├── docs/  ARCHITECTURE.md INSTALLATION_WSL.md WINDOWS_SETUP.md MODELS.md …
│   (also: MODEL_LICENSES, LIGHTING_SYSTEM, PROMPT_GUIDE, SETTINGS,
│    PERFORMANCE, TROUBLESHOOTING, PRIVACY, DEMO)   [created in Task 8]
├── scripts/ install_wsl.sh doctor.sh download_models.sh download_demo.sh run_demo.sh clean_cache.sh
├── examples/ README.md demo.yaml input/.gitkeep backgrounds/
├── src/auto_selftape_agent/
│   __init__.py __main__.py cli.py agent.py config.py settings.py hardware.py logging_config.py
│   video/{probe,reader,writer,audio}.py
│   analyzer/{scene,subject,background,router}.py
│   segmentation/{base,modnet,sam2}.py
│   matting/{base,modnet,vitmatte}.py
│   refinement/{alpha,edges,trimap}.py
│   temporal/{stabilization,optical_flow,smoothing}.py
│   compositing/{background,blend,color_match}.py
│   lighting/{config,prompt_parser,key_fill,rim_light,shadows,vignette}.py
│   rendering/{pipeline,encoder,report}.py
│   quality/{checks,metrics,diagnostics}.py
│   model_manager/{registry,downloader,checksum,licenses}.py
├── tests/ unit/ integration/ fixtures/ test_cli.py
├── benchmarks/ benchmark_models.py benchmark_pipeline.py
└── .github/workflows/ tests.yml lint.yml
```

Note: modules listed for later phases are created **in their phase**, not stubbed early. A module exists only when its task implements and tests it (no claimed-but-empty placeholders).

### Pinned interfaces (later tasks consume exactly these)

```python
# hardware.py
@dataclass class HardwareInfo: python_version: str; torch_version: str | None
    cuda_available: bool; gpu_name: str | None; vram_mb: int | None
    ffmpeg: bool; ffprobe: bool; cpu_count: int; ram_mb: int | None
def probe_hardware() -> HardwareInfo
def choose_device(config, info: HardwareInfo) -> Literal["cuda", "cpu"]  # + OOM retry policy

# video/probe.py
@dataclass class VideoInfo: path: Path; codec: str; width: int; height: int
    fps: float; frame_count: int | None; duration_s: float; has_audio: bool
def probe_video(path: Path) -> VideoInfo          # via ffprobe, raises VideoProbeError

# segmentation/base.py and matting/base.py  (common adapter protocol)
class AlphaModel(Protocol):
    name: str
    def load(self, checkpoint: Path, device: str) -> None: ...
    def predict_alpha(self, frame_rgb: np.ndarray, device: str) -> np.ndarray:
        """frame_rgb: uint8 HxWx3 (already resized to ≤ max_long_edge).
        Returns float32 HxW alpha in [0, 1] at the SAME size as the input frame."""

# lighting/config.py
class LookConfig(BaseModel):
    preset: str = "professional"; dramatic_intensity: int = 35          # 0..100
    key_light_strength: float = 0.55                                      # 0..1
    fill_light_strength: float = 0.30; rim_light_strength: float = 0.10
    shadow_opacity: float = 0.25; shadow_blur: int = 12                   # px
    spotlight_strength: float = 0.15; vignette_strength: float = 0.10
    color_temperature_kelvin: int = 5600
    light_direction: Literal["left", "right", "frontal", "high"] = "left"
    background_blur: float = 0.0; subject_color_match: float = 0.0        # 0..1

# model_manager/
def list_models() -> list[ModelInfo]
def download_model(name: str) -> Path          # resumes to .part, verifies, renames
def verify_model(name: str) -> VerifyResult    # exists + sha256 if known
def show_model_license(name: str) -> str
def remove_model(name: str) -> None

# rendering/pipeline.py
@dataclass class RunReport: model: str; device: str; input_resolution: tuple[int, int]
    inference_long_edge: int; fps: float; duration_s: float; frames_processed: int
    elapsed_s: float; fallbacks: list[str]; warnings: list[str]; errors: list[str]
    look: LookConfig; empty_mask_ratio: float; mask_variation: float
def run_pipeline(input_path: Path, output_path: Path, settings: Settings,
                 look: LookConfig, background: Path) -> RunReport
```

CLI surface (all tasks): `auto-selftape doctor|models list|models download|models verify|models licenses|run|settings show|settings set|settings reset|demo|benchmark`. `run` accepts `--input --output --background --preset --intensity` (+ `--config` later if needed; do not add flags speculatively).

---

### Task 0: Repository + folder (this step, done before any code)

**Files:**
- Create: `.gitignore`, `README.md` (stub clearly marked “not runnable yet”), `IMPLEMENTATION_PLAN.md` (this file)
- Location: `~/projects/auto-selftape-agent/` (Linux FS), `git init -b main`

**Interfaces:**
- Consumes: nothing.
- Produces: empty-but-valid Git repo on branch `main`; the plan every later task cites.

- [ ] **Step 1: Create folder + repo**

```bash
mkdir -p ~/projects/auto-selftape-agent && cd ~/projects/auto-selftape-agent
git init -b main
```

- [ ] **Step 2: Verify**

Run: `git status --short && git branch --show-current`
Expected: the three files untracked; branch `main`.

- [ ] **Step 3: Commit**

```bash
git add .gitignore README.md IMPLEMENTATION_PLAN.md
git commit -m "chore: initialize auto-selftape-agent repository and plan"
```

- [ ] **Step 4: Verify clean tree** — `git status` clean, `git log --oneline -1` shows the commit.
- [ ] **Step 5 (outside the repo):** move the OpenCode session into `~/projects/auto-selftape-agent/` as the final action of this step.

### Task 1: Scaffold, environment, settings/config, `doctor`

**Files:**
- Create: `pyproject.toml`, `Makefile`, `.editorconfig`, `LICENSE` (Apache-2.0), `config/default.yaml`, `config/user_settings.example.yaml`, `config/presets/*.yaml` (5), `src/auto_selftape_agent/{__init__,__main__,cli,config,settings,hardware,logging_config}.py`, `src/auto_selftape_agent/lighting/config.py` (LookConfig), `scripts/install_wsl.sh`, `scripts/doctor.sh`, `models/{README.md,registry.yaml,.gitkeep}`, `assets/backgrounds/README.md`, `assets/generated/.gitkeep`, `tests/test_cli.py`, `tests/unit/test_hardware.py`, `tests/unit/test_config.py`
- Test: `tests/test_cli.py`, `tests/unit/test_hardware.py`, `tests/unit/test_config.py`

**Interfaces:**
- Consumes: Task 0 repo.
- Produces: `probe_hardware()`, `choose_device()`, `load_settings()/save_settings()` against `Settings`/`LookConfig` (pinned above), `auto-selftape doctor` CLI (exists; other subcommands may be registered later — doctor must be real, tested, no placeholder behaviour), dependency groups in `pyproject.toml`: base / ai (torch, torchvision) / dev (pytest, ruff) / optional per-model. `install_wsl.sh` creates `.venv`, installs compatible PyTorch only if missing/broken, installs project, runs `doctor`. Non-negotiables inside the script: refuse to install a Linux NVIDIA driver; verify `nvidia-smi`/CUDA; stop with a clear message if Python <3.11 or >3.12 (do not mutate apt repos).

- [ ] **Step 1: Write failing tests** — `doctor` exits 0 and prints GPU name/VRAM/CUDA/ffmpeg/Python; YAML load + `LookConfig` validation rejects `dramatic_intensity: 101` and accepts the spec §5 example values verbatim.
- [ ] **Step 2: Run tests** — `pytest tests/test_cli.py tests/unit -v` → FAIL (module missing).
- [ ] **Step 3: Implement** the files above; `doctor` prints a Rich table + writes no files. Preset YAMLs carry the §5 professional values and documented variants (natural: intensity 10, rim 0.05; cinematic: 60, key 0.65, rim 0.20, shadow 0.35, vignette 0.20; dramatic: 85, key 0.80, shadow 0.50, vignette 0.30; audition: 20, bg stays clean). `models/registry.yaml` ships MODNet enabled with placeholder URL/hash, ViTMatte-S + SAM2 disabled — exactly as spec §9.
- [ ] **Step 4: Run tests + lint** — `pytest -v && ruff check . && ruff format --check .` → PASS. Fresh-venv smoke: `bash scripts/install_wsl.sh && source .venv/bin/activate && auto-selftape doctor` → report shows RTX 3060 Laptop 6 GB, CUDA true, ffmpeg/ffprobe found.
- [ ] **Step 5: Commit** — `feat: scaffold project, settings/config, hardware doctor`.

**Gate to Task 2:** a fresh clone can install and `doctor` produces a valid report on this machine.

### Task 2: Video I/O (probe, read, write, audio round-trip)

**Files:**
- Create: `src/auto_selftape_agent/video/{probe,reader,writer,audio}.py`, `tests/unit/test_video_probe.py`, `tests/integration/test_video_roundtrip.py`
- Test: as above (integration test generates its fixture with ffmpeg `testsrc` + sine tone — no media files committed).

**Interfaces:**
- Consumes: nothing.
- Produces: `probe_video() -> VideoInfo`, `iter_frames(path) -> Iterator[np.ndarray]` (uint8 BGR? — pin **RGB** everywhere downstream of reader; OpenCV conversions happen only inside reader/writer), `write_video(frames, fps, size, path)`, `mux_audio(video_path, source_path, out_path)` (ffmpeg, `-c:a copy`, warning-not-error when source has no audio).

- [ ] **Step 1: Write failing tests** — probe a generated mp4 (expect width/height/fps/duration/`has_audio`); round-trip: read generated video, rewrite untouched, mux original audio → duration within 0.1 s, audio stream present; no-audio input round-trips with a warning, no crash.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** reader/writer with OpenCV VideoCapture/VideoWriter (mp4v), resampling VFR→constant fps = ffprobe `avg_frame_rate`, preserving input fps otherwise. Audio handled only by ffmpeg mux.
- [ ] **Step 4: Run** → PASS (also on a VFR sample generated with `-vf` timestamps if feasible; else xfail with reason documented).
- [ ] **Step 5: Commit** — `feat: video probe/IO and audio-preserving round-trip`.

**Gate:** an MP4 can be read and rewritten visually unchanged, audio intact.

### Task 3: Model Manager + verified MODNet checkpoint

**Files:**
- Create: `src/auto_selftape_agent/model_manager/{registry,downloader,checksum,licenses}.py`, `scripts/download_models.sh`, `tests/unit/test_model_registry.py`, `tests/unit/test_checksum.py`, `tests/unit/test_downloader.py` (local `http.server`/file fixture, no network in unit tests)
- Test: as above.

**Interfaces:**
- Consumes: `models/registry.yaml` (Task 1), `HardwareInfo` (only for reporting).
- Produces: `list_models/download_model/verify_model/show_model_license/remove_model` (pinned above) wired to CLI `models list|download|verify|licenses`.

- [ ] **Step 1: Verify the MODNet source FIRST (blocking research step):** confirm the official checkpoint URL for `modnet_portrait.ckpt` from the MODNet repository, compute/record its SHA-256 after a test download, and record licence terms. Only then replace the placeholder in `registry.yaml`. If the official URL or hash cannot be verified, stop, document the blocker in `docs/MODELS.md`-to-be and in the task report — do **not** invent values and do not enable a guessed download. ViTMatte-S/SAM2 stay disabled unless the same verification is done for them.
- [ ] **Step 2: Write failing tests** — registry parses Task 1 YAML; checksum of known bytes matches a known SHA-256; download of an entry with `url: null` fails with `ModelNotVerifiedError` and creates no file; download to `.part` then rename only after checksum passes; tampered fixture raises checksum error and leaves no checkpoint.
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** downloader (httpx, resume via Range when the server supports it — degrade gracefully), temp-file-then-rename, install record `models/installed.json` (name, version, source URL, sha256, licence, date, verified flag), weights git-ignored.
- [ ] **Step 5: Run tests + manual gate** — `auto-selftape models list`, `models download` (MODNet only), `models verify` → PASS with real hash; checkpoint loads in a 10-line torch smoke script (feeds a dummy tensor, prints output shape) — full adapter is Task 4.
- [ ] **Step 6: Commit** — `feat: registry-based model manager with verified MODNet checkpoint` (code+registry only, never the checkpoint).

**Gate:** the primary model is downloaded, checksum-verified, licence-recorded, and loadable.

### Task 4: Segmentation/matting — MODNet adapter + alpha preview

**Files:**
- Create: `src/auto_selftape_agent/segmentation/{base,modnet}.py`, `src/auto_selftape_agent/matting/{base,modnet}.py`, `src/auto_selftape_agent/refinement/{alpha,edges}.py` (trimap.py only when ViTMatte is enabled), `src/auto_selftape_agent/analyzer/{scene,subject,background,router}.py` (router: deterministic choice — MODNet default; record why), `tests/unit/test_alpha_refinement.py`, `tests/integration/test_matting_preview.py`
- Test: as above; integration uses one real extracted frame (from the Pexels demo **if the user has downloaded it**, else a clearly-labelled generated/person fixture — never commit the frame if it is stock/third-party beyond licence terms; generate preview into `outputs/`).

**Interfaces:**
- Consumes: `AlphaModel.predict_alpha()` protocol, verified MODNet checkpoint (Task 3), `choose_device()` (Task 1).
- Produces: `MODNetAdapter.predict_alpha(frame_rgb, device) -> float32 alpha 0..1` (resize to inference long-edge ≤ settings `max_long_edge`, run, resize alpha back with bilinear, clip 0..1); refinement helpers `refine_alpha(alpha, frame)` (despill/guided edge tidy, disable-able); `export_alpha_preview(frame, alpha, path)`; router `choose_matting_model(settings, video_info) -> str` returning `"modnet"` for v0.1.0. Raw AND refined alpha saved under `outputs/.../diagnostics/` for debug (spec §2.2).

- [ ] **Step 1: Write failing tests** — refinement on synthetic alpha (0/1/edge values) preserves interior 1s and exterior 0s, softens only the edge band; integration test asserts alpha shape/dtype/range and non-empty mask for a person frame (Review Focus #1/#2 fixtures: dark-on-dark sample if obtainable).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** MODNet inference (batch 1, FP32, `torch.inference_mode`, OOM → Task 1 policy), adapter unload (`del` + `torch.cuda.empty_cache()`) before any second model could load.
- [ ] **Step 4: Run + inspect** — tests PASS; export before/after alpha preview PNG and eyeball hair edges (attach/inspect the image in the task report; do not claim success without looking).
- [ ] **Step 5: Commit** — `feat: MODNet matting adapter with alpha refinement and preview`.

**Gate:** a usable alpha matte (hair included) on a real person frame, preview inspected.

### Task 5: Temporal stabilization

**Files:**
- Create: `src/auto_selftape_agent/temporal/{stabilization,smoothing,optical_flow}.py`, `tests/unit/test_temporal.py`
- Test: synthetic flickering alpha sequence.

**Interfaces:**
- Consumes: refined alpha sequence (Task 4).
- Produces: `stabilize_masks(alphas: Iterator[np.ndarray], strength: float) -> Iterator[np.ndarray]` — causal exponential smoothing in alpha space (no future frames; streaming-friendly), plus `mask_variation(alphas) -> float` metric (mean |Δalpha| between consecutive frames). `optical_flow.py` is created only if smoothing alone fails the gate; otherwise its absence is documented in ARCHITECTURE (YAGNI — do not ship dead code).

- [ ] **Step 1: Write failing test** — alternating 0.2/0.8 checkerboard alpha must come out with lower mean |Δ| after stabilization, subjects' mean alpha within ±0.02 of input mean.
- [ ] **Step 2: Run** → FAIL (or PASS trivially if strength=0 — assert with strength>0).
- [ ] **Step 3: Implement** smoothing; expose `temporal_strength` in Settings (default from spec intent: on, moderate).
- [ ] **Step 4: Run** → PASS; record variation numbers in the task report.
- [ ] **Step 5: Commit** — `feat: temporal mask stabilization and flicker metric`.

**Gate:** consecutive-frame flicker visibly/measurably reduced on a moving-subject clip.

### Task 6: Compositing, `default_studio` generator, procedural lighting

**Files:**
- Create: `src/auto_selftape_agent/compositing/{background,blend,color_match}.py`, `src/auto_selftape_agent/lighting/{key_fill,rim_light,shadows,vignette}.py`, `src/auto_selftape_agent/assets.py` (default-studio generator; alternatively `compositing/background.py:generate_default_studio()` — pick one home in Task 1 review and keep it), `tests/unit/test_compositing.py`, `tests/unit/test_lighting.py`, `tests/unit/test_default_studio.py`
- Test: as above (all synthetic arrays — no media fixtures needed).

**Interfaces:**
- Consumes: alpha (Tasks 4–5), `LookConfig`, `VideoInfo` (size/fps).
- Produces: `generate_default_studio(width, height, path)` (deterministic: vertical warm-grey gradient + soft radial centre light, numpy/Pillow, seed fixed), `load_background(path, size, fps, duration) -> frame source` handling image (cover-crop to size) **and** video (resample fps, loop/trim to duration — Review Focus #5), `composite(frame, bg, alpha) -> uint8 frame`, lighting functions operating on (subject pixels, alpha, bg) returning graded frame: key/fill = soft directional gradient multiplied over subject weighted by alpha; rim = glow along alpha gradient edge on the light side; shadow = blurred, offset, inverted alpha rendered onto bg **behind** subject; spotlight/vignette applied to bg; colour temperature = per-channel gains interpolated around 5600 K neutral; `subject_color_match` blends subject mean colour toward bg ambient. All intensity inputs validated by `LookConfig` ranges.

- [ ] **Step 1: Write failing tests** — composite with alpha≡0 returns bg exactly, alpha≡1 returns frame exactly; default-studio PNG exists, is `(h,w,3)`, deterministic across two calls; background-image cover-crop of a portrait into landscape yields exact target size, centre preserved; each lighting knob at 0.0 is a no-op on its target region; `LookConfig(dramatic_intensity=101)` already rejected in Task 1.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the above; `dramatic_intensity` scales key/shadow/vignette/spotlight around preset values (single documented scaling table in `docs/LIGHTING_SYSTEM.md` stub created here).
- [ ] **Step 4: Run** → PASS. Render one real frame through Tasks 4–6 and inspect: edges, shadow plausibility, no subject colour damage.
- [ ] **Step 5: Commit** — `feat: compositing, default studio generator, procedural lighting`.

**Gate:** a credible single-frame self-tape composite without altering the person.

### Task 7: Prompt parser, Settings CLI, Agent API

**Files:**
- Create: `src/auto_selftape_agent/lighting/prompt_parser.py`, `src/auto_selftape_agent/agent.py`, wire `settings show|set|reset` + `run` override flags in `cli.py`, `tests/unit/test_prompt_parser.py`, `tests/unit/test_settings_cli.py`
- Test: as above.

**Interfaces:**
- Consumes: `LookConfig`, `Settings` load/save (Task 1), presets (Task 6 values).
- Produces: `prompt_to_look_config(prompt: str, base: LookConfig) -> LookConfig` — deterministic keyword/number rules, documented in `docs/PROMPT_GUIDE.md` stub: preset words (cinematográfico/cinematic, dramático/dramatic, natural, profesional/professional, audition), intensity extraction (`60%`, `intensidad 60`), light words (izquierda/left, derecha/right, frontal, cálida/warm → rim + temp −300 K steps, suave/soft → key ↓…), explicit “mantén el rostro/no cambies a la persona” → no-op assertion (parser never touches subject-preservation flags). Any unrecognised instruction is ignored-but-reported in `warnings`, never passed downstream. `agent.py`: `build_look(prompt, preset=None) -> LookConfig`, `run_job(input, output, prompt=None, preset=None, background=None, intensity=None) -> RunReport` (delegates to Task 8 pipeline; until Task 8 lands this task's tests cover parsing/settings only and `run_job` is added in Task 8 — sequence dependency recorded, not stubbed).

- [ ] **Step 1: Write failing tests** — the spec §4 example prompt (cinematic, left soft key, warm rim, intensity 60) yields preset=cinematic, intensity=60, `light_direction="left"`, rim>0; gibberish prompt returns base config + warning; `settings set look.preset cinematic` persists to `user_settings.yaml` (tmp_path) and `settings reset` restores packaged defaults; CLI `run --preset/--intensity` overrides do **not** rewrite the settings file.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** parser + settings commands (`settings show` prints effective merged config).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `feat: prompt-to-LookConfig parser, settings CLI`.

**Gate:** a prompt produces a validated `LookConfig`; settings persist and round-trip.

### Task 8: Pipeline orchestration, demo, docs, benchmarks, CI, v0.1.0

**Files:**
- Create: `src/auto_selftape_agent/rendering/{pipeline,encoder,report}.py`, `src/auto_selftape_agent/quality/{checks,metrics,diagnostics}.py`, `agent.run_job()` completion, `scripts/{download_demo,run_demo,download_models,doctor,clean_cache}.sh` (remaining scripts), `examples/{README.md,demo.yaml}`, `docs/{ARCHITECTURE,INSTALLATION_WSL,WINDOWS_SETUP,MODELS,MODEL_LICENSES,LIGHTING_SYSTEM,PROMPT_GUIDE,SETTINGS,PERFORMANCE,TROUBLESHOOTING,PRIVACY,DEMO}.md`, `THIRD_PARTY_NOTICES.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `benchmarks/{benchmark_models,benchmark_pipeline}.py`, `.github/workflows/{tests,lint}.yml`, final `README.md` (English, spec §12 structure) + optional `README.it.md`, `tests/integration/test_pipeline_end_to_end.py`
- Test: as above.

**Interfaces:**
- Consumes: everything (Tasks 1–7) via pinned interfaces.
- Produces: `run_pipeline(...)` (pinned), CLI `run/demo/benchmark` fully wired, `outputs/demo/{original,result,before_after.png,alpha_preview.mp4,report.json,diagnostics/{original_frame,raw_mask,refined_mask,composite_frame}.png}`, demo script flow: run `doctor` → verify models → verify user-downloaded Pexels file exists in `examples/input/` (print official URL + licence summary + manual steps; **no scraping**) → generate `default_studio` → process with `cinematic` → preserve audio → report.

- [ ] **Step 1: Write failing e2e test** — tiny generated video (ffmpeg testsrc + a synthetic moving “person” only for pipeline-shape purposes) + generated bg → output exists, same fps/duration (±1 frame), audio stream present, `report.json` contains every pinned `RunReport` field, masks diagnostics written. (Real-person quality is the manual gate below, not this test.)
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** pipeline with progress (Rich/tqdm: phase, model, inference resolution, device), OOM policy from Task 1, empty-mask guard (Review Focus #1: abort with clear error + diagnostics instead of emitting an empty-subject video), encoder (H.264 mp4, CRF default documented) + audio mux (Task 2), QC metrics (fps processed, s/frame, peak VRAM/RAM when measurable, % empty-mask frames, mask variation, A/V duration delta).
- [ ] **Step 4: Docs/CI/benchmarks** — write all docs listed; CI: ubuntu-latest, Python 3.11+3.12, `pytest` + `ruff` (no GPU in CI: unit tests must not require CUDA — adapters lazy-load); benchmarks print the §14 metric set on this machine (RTX 3060 6 GB) and PERFORMANCE.md records **measured** numbers only.
- [ ] **Step 5: Run everything** — `pytest -v && ruff check . && bash scripts/doctor.sh && auto-selftape benchmark` (record output).
- [ ] **Step 6: Manual demo gate** — with the user's Pexels download in `examples/input/`: `bash scripts/run_demo.sh`; inspect `before_after.png`, alpha preview, and play `result.mp4` (hair, shoulders, hands, fast motion, lighting changes). Fix defects found; do not sign off on metrics alone.
- [ ] **Step 7: Acceptance checklist (spec §14, v0.1.0)** — verify each: repeatable WSL2 install · GPU diagnostics · model download+verify · real MP4 processed · automatic `default_studio` replacement · custom background selectable · audio preserved · no generative person alteration · temporally stable mask · JSON report · CUDA error handling · user-runnable demo · README+install docs complete.
- [ ] **Step 8: Commit(s)** — `feat: end-to-end pipeline, demo, docs, CI` then `chore: release v0.1.0` (version bump + CHANGELOG). **No push/remote creation without explicit user approval** (GitHub username to be supplied; replace `YOUR_USERNAME` everywhere only then).

**Gate (definition of v0.1.0):** a new user clones → installs → downloads models → completes the demo following only the README.

## Self-Review (writing-plans checklist, performed at plan creation)

1. **Spec coverage** — §1 product→Tasks 2,6,8; §2 pipeline/modules→Tasks 1–8 file map; §3 models/router→Tasks 3,4; §4 lighting/prompt→Tasks 6,7; §5 settings→Tasks 1,7; §6 structure→File Map (each file created in exactly one task); §7 WSL→Task 1 + Global Constraints; §8 deps→Task 1 pyproject groups; §9 Model Manager→Task 3; §10 CLI→Tasks 1,3,7,8; §11 demo→Task 8; §12 README→Task 8; §13 licences→Tasks 1 (LICENSE), 3 (registry licences), 8 (MODEL_LICENSES/THIRD_PARTY_NOTICES); §14 tests/acceptance→every task + Task 8 checklist; §15 phases→Tasks 1–8 gates; §16 build instructions→Global Constraints + discipline; §17 order→task sequence (env → one model → pipeline → quality → agent → demo/GitHub); §18 one-model-at-a-time→Global Constraints + Task 4 unload step. No spec section is unowned.
2. **Step scan** — every step names one checkable action with its command/expected result or exact values (spec §5 numbers are pinned verbatim in Task 1/6 and in `LookConfig`). Remaining judgment calls are confined to function bodies and are flagged as such (e.g. Task 3 Step 1 verification outcome, Task 5 optical-flow YAGNI decision).
3. **Type consistency** — `HardwareInfo`, `VideoInfo`, `AlphaModel.predict_alpha`, `LookConfig`, `ModelInfo/VerifyResult`, `RunReport`, `prompt_to_look_config` are defined once above and reused by name in Tasks 1–8; CLI flag names are identical in §10 summary, Task 7 and Task 8.
4. **Review Focus** — all five classes (+unverified checkpoint) map to owning tasks/tests: #1→Tasks 4/8, #2→Tasks 4/5, #3→Task 2, #4→Tasks 1/8, #5→Task 6, #6→Task 3.
5. **Proportion** — the plan is longer than a minimal spec restatement but contains no function bodies; it is decision-dense (files, names, values, gates) and shorter than re-deriving it from the 18-section source spec. No “TBD”, “handle edge cases”, or undefined-function lines remain except the deliberately gated Task 3 verification and Task 5 optical-flow contingency, both with explicit decision rules.

## Execution Handoff

Plan complete. **Before any Task 1+ implementation:** the user reviews this plan and chooses the execution method (subagent-driven — fresh implementer + reviewer per task — or native — implemented in-session task-by-task with a final whole-branch review), and confirms the two recorded adaptations (Python 3.11–3.12 support; RTX 3060 Laptop 6 GB as the concrete 6 GB reference instead of RTX 2060).
Task 0 (this step) is already executed: folder + Git repo + this plan committed, session moved into the project.
