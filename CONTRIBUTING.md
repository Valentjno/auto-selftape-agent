# Contributing

Thanks for helping improve auto-selftape-agent.

## Setup

```bash
bash scripts/install_wsl.sh
source .venv/bin/activate
```

## Before committing

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
bash scripts/doctor.sh
auto-selftape benchmark --frames 10   # smoke check (synthetic clip fallback)
```

- Tests must not require a GPU, network, model checkpoints or the demo
  clip: integration tests skip gracefully when those are absent.
- Never commit media, checkpoints, outputs or `.venv` (all git-ignored).

## Style of work (phased ledger)

This project was built task-by-task against `IMPLEMENTATION_PLAN.md`
with a ledger in `.superpowers/sdd/`. Contributions that extend the
pipeline should likewise: state the interface change, add/extend tests
first (RED), implement, and record evidence (actual command output).
Fixes to deferred minors are welcome — check the ledger's deferred
lists before opening a change.

## Reporting bugs

Include `auto-selftape doctor` output, the run report JSON
(`<output>.mp4.report.json`) and, for mask issues, the diagnostics
folder. Do not attach personal videos beyond what's needed.
