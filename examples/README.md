# examples/

## Demo input (manual download — never bundled, never auto-downloaded)

The demo uses Pexels video **7415952** ("Video of a Man Talking" by
Kampus Production, 3840×2160 @ 25 fps, landscape 16:9, ~10 s):

1. Open the official page: <https://www.pexels.com/video/video-of-a-man-talking-7415952/>
2. Download the UHD 3840×2160 @ 25 fps MP4 manually.
3. Place it in this folder as:
   `pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4`
   (i.e. `examples/input/pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4`).
   `examples/input/` is git-ignored so the file is never committed.

Licence: <https://www.pexels.com/license/> — © Kampus Production; Pexels
content is free to use and modify under the Pexels Licence (attribution
appreciated, not required), but **do not redistribute** the stock file itself
as part of this repository. That is why the demo video is downloaded by
you, from Pexels, and is not bundled here. Rights holders: preview material
in the README will be removed promptly on request (open an issue).

Check with `bash scripts/download_demo.sh`.

## demo.yaml

`demo.yaml` pins the demo input filename, the `cinematic` preset and the
output path (`outputs/demo/result.mp4`). Override the input per run with
`auto-selftape demo --input PATH`.

## Expected outputs (after `auto-selftape demo` / `bash scripts/run_demo.sh`)

`outputs/demo/` (git-ignored, generated locally):

- `result.mp4` — processed video (audio preserved when the input has it)
- `original.mp4` — copy of the input
- `before_after.png` — original | result side-by-side (mid frame)
- `alpha_preview.mp4` — refined mattes as greyscale video
- `report.json` — pipeline run report
- `diagnostics/` — per-frame PNGs (frame 0 and mid frame)

Runtime expectations (measured): on the reference machine (RTX 3060 Laptop
6 GB, WSL2) MODNet inference is ~38 ms/frame at the default 768px long
edge, but at 3840×2160 the full pipeline is lighting-bound: a measured
80-frame excerpt of this clip took ~218 s (≈0.37 fps end-to-end), so the
full ~10 s clip is a ~10-minute-class render. For a quick first check,
trim the input with ffmpeg to a few seconds before running the demo.
See `docs/PERFORMANCE.md` for measured numbers. CPU-only runs work but
are much slower.
