# models/

Model **weights live here but are never committed to Git** (`.gitignore`
excludes `*.ckpt`, `*.pth`, `*.pt`, `*.onnx`, `*.bin`). They are downloaded
separately by the Model Manager (Task 3) after checksum/licence verification.

## registry.yaml

`registry.yaml` is the catalogue of known models. As shipped in Task 1 it
contains **placeholder** checkpoint sources only:

- `modnet` — enabled, primary portrait matting (Apache-2.0)
- `vitmatte_s` — disabled, optional refinement (MIT)
- `sam2_tiny` — disabled, optional tracking (Apache-2.0)

Every entry has `url: "DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE"` and
`sha256: null` with `verified: false`. Task 3 verifies the official source
for each model before any real URL/hash is recorded — values are never
invented. Each model/checkpoint remains under its own licence.
