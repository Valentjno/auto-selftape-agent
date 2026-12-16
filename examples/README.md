# examples/

## Demo input (manual download — never bundled, never auto-downloaded)

The demo uses Pexels video **4994144** ("Man sitting while talking",
720×1280 @ 25 fps):

1. Open the official page: <https://www.pexels.com/video/man-sitting-while-talking-4994144/>
2. Download the HD 720×1280 @ 25 fps MP4 manually.
3. Place it in this folder as:
   `pexels-4994144-man-sitting-while-talking-hd_720_1280_25fps.mp4`
   (i.e. `examples/input/pexels-4994144-man-sitting-while-talking-hd_720_1280_25fps.mp4`).
   `examples/input/` is git-ignored so the file is never committed.

Licence: <https://www.pexels.com/license/> — Pexels content is free to use
under the Pexels Licence, but **do not redistribute** the stock file itself
as part of this repository. That is why the demo video is downloaded by
you, from Pexels, and is not bundled here.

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
edge; the full 523-frame 720×1280 demo clip takes ~113 s end to end
including lighting/compositing/encoding (~4.6 fps overall, lighting-bound).
See `docs/PERFORMANCE.md` for measured numbers. CPU-only runs work but
are much slower.
