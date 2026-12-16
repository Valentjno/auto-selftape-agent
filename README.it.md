# auto-selftape-agent

Sostituzione locale del background e relighting cinematografico per self-tape:
elaborazione 100% locale, persona/performance/audio originali preservati,
nessuna rigenerazione generativa.

![Demo prima/dopo: footage originale (sinistra) vs. background sostituito con luce cinematografica (destra)](assets/demo-before-after.gif)

*Stessa performance — cambiano solo background e illuminazione. Generata in locale
con `bash scripts/run_demo.sh` dalla [clip demo Pexels](https://www.pexels.com/video/man-sitting-while-talking-4994144/)
(non inclusa nel repository), mostrata in crop 16:9 come i veri self-tape (orizzontali).
Requisiti minimi onesti (misurati): Windows 11 + WSL2
Ubuntu 24.04, Python 3.11–3.12, FFmpeg+ffprobe; GPU 6 GB consigliata (~4,6 fps @720p),
CPU-only possibile ma ~1,5 fps (~17 min per 1 min di video), RAM 8 GB consigliata,
disco ≥ 8 GB. Dettagli nel [README in inglese](README.md).*

> [!IMPORTANT]
> **Agent-first:** il percorso più veloce è dare il prompt qui sotto a un coding
> agent (OpenCode, Codex, Claude Code, …). Tutti i comandi sono documentati anche
> per l’uso manuale nel [README in inglese](README.md), e ogni passo è
> ri-eseguibile in sicurezza.

## Prompt per coding agent

Apri il repo con il tuo coding agent e incolla questo prompt (in inglese, come
funziona meglio con gli agent):

```text
You are working in a fresh checkout of auto-selftape-agent (local AI background
replacement for self-tape videos, WSL2-first). Set it up and prove it works
end-to-end. Do not edit application code unless a verification step below fails
because of a real bug — and report any fix you make.

1. Verify the environment: WSL2 + Ubuntu 24.04, Python 3.11–3.12, ffmpeg and
   ffprobe on PATH, and an NVIDIA GPU via the Windows host driver. Never install
   a Linux NVIDIA driver inside WSL.
2. Run `bash scripts/install_wsl.sh`, activate with `source .venv/bin/activate`,
   then run `auto-selftape doctor` and show me the full report. If something is
   missing, fix the environment — do not hide it by editing code.
3. Download and verify the model: `auto-selftape models download modnet`, then
   `auto-selftape models verify` and `auto-selftape models licenses`. Never invent
   checkpoint URLs or hashes; model weights stay out of Git.
4. Run `bash scripts/verify.sh`. Doctor, lint, and the full test suite must pass.
5. Prepare the demo input with `bash scripts/download_demo.sh` and follow its
   guidance (the Pexels demo video is downloaded manually by the user into
   examples/input/ — never scrape it or bundle it in the repo). If the file is
   already there, continue.
6. Run `bash scripts/run_demo.sh`. Confirm outputs/demo/result.mp4 is a playable
   H.264 video, and show me outputs/demo/report.json (device, model,
   empty-mask ratio, warnings, fallbacks).
7. Report back: the doctor summary, test result, demo result (frames processed,
   elapsed time, warnings/fallbacks), and anything you fixed. Do not claim
   success for steps you did not actually run.
```

Con OpenCode: `opencode run "Incolla qui il prompt"`. Con Codex/Claude Code:
incolla lo stesso prompt in una sessione interattiva aperta nella root del repo.

## Uso manuale (senza agent)

```bash
git clone https://github.com/valentjno/auto-selftape-agent.git
cd auto-selftape-agent
bash scripts/install_wsl.sh        # idempotente: ri-eseguibile senza danni
source .venv/bin/activate
auto-selftape doctor
auto-selftape models download
bash scripts/download_demo.sh      # scarica manualmente il video Pexels in examples/input/
bash scripts/run_demo.sh           # output in outputs/demo/

auto-selftape run --input input.mp4 --output output.mp4 \
  --preset cinematic --intensity 60 \
  --prompt "Soft key light from the left, warm rim light"
```

Verifica completa ri-eseguibile (doctor + lint + 262 test):

```bash
bash scripts/verify.sh
```

Prestazioni misurate: MODNet ≈ 38 ms/frame; pipeline completa ≈ 4,6 fps
sulla demo 720×1280 (523 frame in ~113 s). Dettagli, settings, preset,
riferimenti e licenze: [README.md](README.md) e la cartella [docs/](docs/).
Codice Apache-2.0 ([LICENSE](LICENSE)); documentazione CC BY 4.0; modelli e
demo con le proprie licenze ([docs/MODEL_LICENSES.md](docs/MODEL_LICENSES.md)).
