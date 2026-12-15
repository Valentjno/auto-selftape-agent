# Model licences

## MODNet (enabled, verified)

- Code and checkpoint: **Apache-2.0**, upstream
  <https://github.com/ZHKKKe/MODNet> (upstream `LICENSE` covers code and
  pretrained models).
- Registry entry `modnet`: checkpoint
  `modnet_photographic_portrait_matting.ckpt` from the official Google
  Drive folder linked in the upstream `pretrained/README.md`
  (Drive file id `1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz`), saved locally as
  `models/modnet_portrait.ckpt`.
- SHA-256:
  `7c22235f0925deba15d4d63e53afcb654c47055bbcd98f56e393ab2584007ed8`
  (in `models/registry.yaml`; checked by `auto-selftape models verify`).
- Vendored architecture: the network implementation in
  `src/auto_selftape_agent/matting/_modnet_arch.py` is adapted from the
  upstream Apache-2.0 MODNet implementation. That module's header carries
  the notice "Copyright the MODNet authors. Licensed under the Apache
  License, Version 2.0 — see the repository LICENSE file", plus attribution
  and local adaptations; the full Apache-2.0 licence text is the
  repository `LICENSE` (the same licence covering this project's code).

## ViTMatte-S / SAM2 (disabled placeholders)

`vitmatte_s` (repo <https://github.com/hustvl/ViTMatte>, registry licence
field: MIT) and `sam2_tiny` (repo
<https://github.com/facebookresearch/sam2>, registry licence field:
Apache-2.0) are **disabled placeholders**: their registry URL is the
literal placeholder `DA_CONFIGURARE_DOPO_VERIFICA_DELLA_FONTE`,
`sha256: null`, `verified: false`. Their source licences are
**unverified for download** — no checkpoint may be fetched until the
official source, file and hash are verified the same way MODNet was.
Downloads of these entries are refused by the model manager.

## This project

Code: Apache-2.0 (`LICENSE`). Per-model/checkpoint terms always remain
those of their upstream owners; see also `THIRD_PARTY_NOTICES.md`.
