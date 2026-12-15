# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ffprobe not found on PATH` / doctor `ffprobe MISSING` | Install ffmpeg (`sudo apt install ffmpeg` on Ubuntu/WSL) or put a static `ffprobe` build on PATH. The probe parses ffprobe JSON. |
| `checkpoint ... missing or failed verification` | Run `auto-selftape models download modnet`, then `auto-selftape models verify`. Drive-hosted downloads can be flaky — retry; SHA-256 gates integrity. |
| CUDA OOM (`fallbacks` in report) | Expected policy: inference long edge is halved (floor 256) and the frame retried; repeated OOM reloads on CPU. Lower `processing.max_long_edge` in settings for a persistently small GPU. |
| `empty-mask guard aborted the run` | The matting model found no subject in ≥50% of frames. Check the diagnostics (`<stem>_diagnostics/`) and report; try a better-lit clip / closer framing. No output video is written in this case (by design). |
| `input has no audio track` warning | The input has no audio stream — output is video-only. (The Pexels demo clip has no audio track.) |
| `no frames provided` / 0 frames processed | The input decoded to zero frames; re-check the file with ffprobe. |
| `background file not found` | Only the configured default asset (`default_studio.png`) is auto-generated; any other missing background is an error — pass an existing `--background`. |
| Download stalls on Google Drive | Re-run `auto-selftape models download modnet` (it reports progress); verify afterwards. Never place unverified weight files in `models/` manually without checking the registry SHA-256. |
| CUDA unavailable in WSL (`doctor`) | Install the NVIDIA driver on **Windows only**, `wsl --update`, then re-run `scripts/install_wsl.sh` (see `docs/WINDOWS_SETUP.md`). CPU fallback works meanwhile. |
