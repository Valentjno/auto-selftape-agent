# Models

Registry: `models/registry.yaml` (name, role, source URL, expected
SHA-256, licence, enabled/verified flags). Weights are downloaded into
`models/` and **never committed to Git** (`.gitignore` excludes
`*.ckpt/*.pth/*.pt/*.onnx/*.bin`).

## Commands

```bash
auto-selftape models list
auto-selftape models download modnet     # or: bash scripts/download_models.sh
auto-selftape models verify              # presence + SHA-256 (all, or one NAME)
auto-selftape models licenses
```

Downloads of disabled/unverified registry entries are refused. A
download whose SHA-256 does not match the registry is discarded.

## Photographic vs webcam checkpoint (decision summary)

Task 4 compared the upstream **photographic-portrait** checkpoint
(registry default, SHA-256 `7c22235f…`) against the webcam variant on
the Pexels demo clip: mask variation 0.007899 vs 0.008012 (ratio 0.99,
within the pre-agreed ≤1.25 threshold) and comparable/better soft-edge
detail, so **photographic stays the default**. Full evidence table in
`models/README.md`. The webcam weights remain a drop-in alternative
(same architecture/loader) if future flicker work prefers them.

See `docs/MODEL_LICENSES.md` for licences and provenance.
