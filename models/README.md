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
on the Pexels demo clip (id 4994144, `examples/input/`, git-ignored):
3 stills + a 30-frame clip, both adapters at `max_long_edge=768` on the
RTX 3060. Clip mask variation (mean |Δalpha| between consecutive frames)
was 0.00790 (photographic) vs 0.00801 (webcam) — comparable (ratio 0.99),
and the photographic stills were at least as clean on hair edges (head
soft-band fraction 2.47% vs 2.37%). Per the pre-agreed decision rule the
registry default therefore **stays photographic**
(`7c22235f…`); the webcam weights remain a drop-in alternative (same
loader) if later flicker work (Task 5) prefers them. Preview PNGs and
`results.json` from the comparison live in `outputs/task4_compare/`
(git-ignored).

PLACEHOLDER entries keep `url: "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"`,
`sha256: null` and `verified: false`. Values are never invented — a model's
real URL/hash is recorded only after its official source is verified.
Downloads of disabled or unverified models are refused. Each model/checkpoint
remains under its own licence (`auto-selftape models licenses`).
