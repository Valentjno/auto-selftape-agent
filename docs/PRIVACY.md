# Privacy

auto-selftape-agent is **fully local**:

- no uploads of your media, prompts or settings anywhere;
- no telemetry, analytics or phone-home of any kind;
- the only network use is the explicit model download
  (`auto-selftape models download ...` from the official upstream
  source in `models/registry.yaml`) and package installation.

Your media stays on your machine:

- inputs/outputs are the file paths you pass on the command line;
- run reports and diagnostics PNGs are written next to your output
  (`<output>.mp4.report.json`, `<output_stem>_diagnostics/`) and contain
  only run metadata (device/model, resolution, metrics, look values) —
  no frame content beyond the diagnostics you generate locally.

Model checkpoints and demo media are git-ignored and never committed.
