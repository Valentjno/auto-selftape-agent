# Demo walkthrough

## Prerequisites

1. Installed environment: `bash scripts/install_wsl.sh` + `source .venv/bin/activate`.
2. Model: `auto-selftape models download modnet` (verify with `auto-selftape models verify`).
3. Demo input: download Pexels 7415952 ("Video of a Man Talking" by Kampus
   Production, 3840×2160 @ 25 fps, landscape) manually into `examples/input/`
   (see `examples/README.md`; `bash scripts/download_demo.sh` checks). The
   full ~10 s 4K clip takes ~10 minutes to process on the reference machine —
   trim to a few seconds with ffmpeg for a quick first check.

## Run

```bash
bash scripts/run_demo.sh
# equivalent:
auto-selftape demo            # or: auto-selftape demo --input PATH
```

The demo processes the clip with the `cinematic` preset (see
`examples/demo.yaml`), generates the `default_studio` background if
missing, preserves audio when present, and runs with diagnostics on.

## Expected outputs (`outputs/demo/`, git-ignored)

- `result.mp4` — processed video, same resolution/fps/duration as input
- `original.mp4` — copy of the input for comparison
- `before_after.png` — original | result (mid frame)
- `alpha_preview.mp4` — refined mattes as greyscale video
- `report.json` — run report (`device: cuda`, `model: modnet`,
  `empty_mask_ratio < 0.5`, mask variation reported)
- `diagnostics/` — frame-0 and mid-frame PNGs
  (original / raw mask / refined mask / composite / before-after)

Inspect `before_after.png` and `alpha_preview.mp4` for hair edges,
shoulders, hands and fast motion; check `report.json` for fallbacks or
the `input has no audio track` warning (the Pexels clip has no audio).

If the input is missing, both the script and the CLI print the official
Pexels page + licence URL and manual steps, then exit 1 — stock media is
never scraped or downloaded automatically.
