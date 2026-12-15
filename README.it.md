# auto-selftape-agent (versione italiana ridotta)

Sostituzione locale del background e rilluminazione cinematografica per
video di self-tape audition: tutto avviene sulla tua macchina (WSL2),
nessun upload, nessuna telemetria, nessun modello generativo sulla
persona. L'audio originale viene preservato.

> Questa è una versione ridotta in italiano. La documentazione completa
> (in inglese) è in [`README.md`](README.md) e in `docs/`.

## Avvio rapido

```bash
bash scripts/install_wsl.sh
source .venv/bin/activate
auto-selftape doctor
auto-selftape models download modnet
auto-selftape models verify
auto-selftape run --input input.mp4 --output output.mp4 \
  --prompt "warm rim light from the right" --intensity 35
bash scripts/run_demo.sh   # demo (richiede download manuale del clip Pexels)
```

## Comandi principali

- `run` — elabora un video (preset, prompt, intensity, background custom)
- `demo` — pipeline di esempio con diagnostica in `outputs/demo/`
- `benchmark` — misura onesta delle prestazioni sulla tua macchina
- `models` / `settings` / `doctor` — modelli, configurazione, diagnostica hardware

## Documentazione

- Architettura: `docs/ARCHITECTURE.md`
- Installazione WSL/Windows: `docs/INSTALLATION_WSL.md`, `docs/WINDOWS_SETUP.md`
- Luci e prompt: `docs/LIGHTING_SYSTEM.md`, `docs/PROMPT_GUIDE.md`
  (il parser accetta frammenti in italiano, es. "luce calda da destra")
- Modelli e licenze: `docs/MODELS.md`, `docs/MODEL_LICENSES.md`
- Prestazioni misurate: `docs/PERFORMANCE.md`
- Risoluzione problemi: `docs/TROUBLESHOOTING.md`
- Privacy (100% locale): `docs/PRIVACY.md`

Per i dettagli completi rimanda a [`README.md`](README.md).
