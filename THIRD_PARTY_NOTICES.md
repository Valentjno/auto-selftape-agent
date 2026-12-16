# Third-party notices

## MODNet (matting model + vendored architecture)

- Upstream: <https://github.com/ZHKKKe/MODNet> — **Apache License 2.0**
  (upstream `LICENSE` covers code and pretrained models).
- The network implementation vendored in
  `src/auto_selftape_agent/matting/_modnet_arch.py` is adapted from the
  upstream Apache-2.0 implementation; that module's header carries
  "Copyright the MODNet authors. Licensed under the Apache License,
  Version 2.0 — see the repository LICENSE file" plus attribution and
  local adaptations, and the full Apache-2.0 text is the repository
  `LICENSE`.
- Checkpoint `modnet_portrait.ckpt` (upstream
  `modnet_photographic_portrait_matting.ckpt`, Drive file id
  `1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz`) is **not** distributed in this
  repository; it is downloaded separately and verified against
  `models/registry.yaml` (SHA-256
  `7c22235f0925deba15d4d63e53afcb654c47055bbcd98f56e393ab2584007ed8`).

## Pexels demo video (not bundled)

The demo clip (Pexels 7415952, © Kampus Production) is **not** part of this
repository: it is downloaded manually from
<https://www.pexels.com/video/video-of-a-man-talking-7415952/> under the
[Pexels Licence](https://www.pexels.com/license/) and placed in the
git-ignored `examples/input/`. The licence grants free use and modification
for personal/commercial purposes (attribution appreciated, not required;
see also the [Terms of Service §5–6](https://www.pexels.com/terms-of-service));
the stock file itself is never redistributed here. Small derived previews
of a locally processed test excerpt appear in the README for documentation.
Removal on request: rights holders can open an issue and any such preview
material will be taken down promptly.

## Major dependencies

PyTorch/torchvision (BSD-style), OpenCV (`opencv-python-headless`),
NumPy, Pillow, pydantic, PyYAML, Typer/rich, tqdm, httpx, pytest, ruff —
each under its own licence; see `pyproject.toml` for the pinned set.
ffmpeg/ffprobe are external system tools invoked via subprocess.
