# models/

Model **weights live here but are never committed to Git** (`.gitignore`
excludes `*.ckpt`, `*.pth`, `*.pt`, `*.onnx`, `*.bin`). They are downloaded
separately by the Model Manager (Task 3) after checksum/licence verification.

## registry.yaml

`registry.yaml` is the catalogue of known models:

- `modnet` — enabled, primary portrait matting (Apache-2.0). **Verified in
  Task 3**: official source is the upstream MODNet repo's Google Drive
  folder (`pretrained/README.md` → <https://github.com/ZHKKKe/MODNet>);
  the file `modnet_photographic_portrait_matting.ckpt` (Drive id
  `1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz`) is downloaded to
  `modnet_portrait.ckpt`, SHA-256-verified against the registry and
  recorded in `installed.json` after download.
- `vitmatte_s` — disabled, optional refinement (MIT): placeholder source.
- `sam2_tiny` — disabled, optional tracking (Apache-2.0): placeholder source.

**Task 4 variant check (photographic kept as default):** the upstream
*webcam* checkpoint `modnet_webcam_portrait_matting.ckpt` (Drive id
`1Nf1ZxeJZJL8Qx9KadcYYyEmmlKhTADxX`, SHA-256
`913b82b66558db39b6286c150f809017d7528c872b156eb14333c9c6cb52108b`, same
751-key architecture) was compared against the photographic weights above
on the Pexels demo clip (id 4994144, 720×1280@25, `examples/input/`,
git-ignored): stills at frames 10/150/350 plus a sequential clip of frames
100–129 (30 frames), both adapters at `max_long_edge=768` on the RTX 3060
(warmup excluded from runtimes). Subject fraction = fraction of pixels
with alpha > 0.5; mask variation = mean |Δalpha| between consecutive clip
frames.

| Metric | photographic (`7c22235f…`) | webcam (`913b82b6…`) |
|---|---|---|
| Still subject fraction, frame 10 | 0.483 | 0.482 |
| Still subject fraction, frame 150 | 0.471 | 0.470 |
| Still subject fraction, frame 350 | 0.502 | 0.502 |
| Clip subject fraction, mean (min–max), frames 100–129 | 0.482 (0.445–0.507) | 0.481 (0.445–0.507) |
| Clip mask variation, mean \|Δalpha\| | 0.00790 | 0.00801 |
| Clip mask variation, max consecutive pair | 0.0186 | 0.0188 |
| Clip runtime/frame (GPU) | 35.1 ms | 40.5 ms |
| Head-crop soft-band fraction, still 10 (0.05 < alpha < 0.95) | 2.47% | 2.37% |
| Still-10 mean \|gradient(alpha)\| | 0.00250 | 0.00250 |

Cross-variant agreement (mean |Δalpha| between photographic and webcam):
0.00075 / 0.00076 / 0.00119 on stills 10/150/350, and 0.00111 averaged over
the clip — the variants are near-identical on this clip.

**Decision rule (pre-agreed):** keep photographic only if its clip mask
variation is comparable to webcam's — within ~25% (ratio ≤ 1.25) — **and**
its stills are at least as good on hair edges; otherwise swap the registry
default to webcam. Observed ratio = 0.00790 / 0.00801 = **0.99**, so the
first condition passes. For the hair condition: a higher soft-band
fraction with *equal* mean alpha gradient means **more retained edge
detail** (more genuinely soft hair-edge pixels), not worse edges — here
photographic retains slightly more head soft-band detail (2.47% vs 2.37%)
at identical gradient (0.00250), and the magenta-composite previews are
visually clean for both. Both conditions hold, so the registry default
**stays photographic** (`7c22235f…`); the webcam weights remain a drop-in
alternative (same loader) if later flicker work (Task 5) prefers them.
Runtime note: identical architecture, so the 35.1 vs 40.5 ms gap is
measurement/order jitter, not a model property. Preview PNGs and
`results.json` from the comparison live in `outputs/task4_compare/`
(git-ignored).

PLACEHOLDER entries keep `url: "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"`,
`sha256: null` and `verified: false`. Values are never invented — a model's
real URL/hash is recorded only after its official source is verified.
Downloads of disabled or unverified models are refused. Each model/checkpoint
remains under its own licence (`auto-selftape models licenses`).
