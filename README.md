# auto-selftape-agent

Local AI-powered background replacement and cinematic relighting for self-tape videos.

> **Status:** Phase 0 — repository created. Implementation has not started yet.
> The full, task-by-task plan is in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).
> There is no runnable code, no model download, and no demo asset in this commit yet.

## What this project will be

- Open-source, local-first video pipeline: replace a self-tape's original
  background with a professional studio background (default: `default_studio`),
  preserving the original person, performance, and audio.
- Runs in WSL2 (Ubuntu 24.04) on a Windows 11 host, using the Windows NVIDIA
  driver exposed to WSL. CPU fallback is supported.
- A single CLI (`auto-selftape`) usable independently of any agent or UI;
  downstream clients (coding agents, a future Web UI) drive the same engine.

See `IMPLEMENTATION_PLAN.md` for the architecture, file map, phases,
quality priorities, and v0.1.0 acceptance criteria.

## Planned quick start (not available yet)

```bash
bash scripts/install_wsl.sh
source .venv/bin/activate
auto-selftape doctor
auto-selftape models download
auto-selftape run --input input.mp4 --output output.mp4
```

## License (planned)

- Code: Apache-2.0
- Documentation: CC BY 4.0
- External models and demo assets: their original licenses — see
  `docs/MODEL_LICENSES.md` (to be created in Task 8) and the model registry.
