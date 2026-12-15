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

PLACEHOLDER entries keep `url: "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"`,
`sha256: null` and `verified: false`. Values are never invented — a model's
real URL/hash is recorded only after its official source is verified.
Downloads of disabled or unverified models are refused. Each model/checkpoint
remains under its own licence (`auto-selftape models licenses`).
