# Performance (measured)

All numbers below were actually measured on the reference machine —
**RTX 3060 Laptop GPU, 6143 MB VRAM, WSL2 (Ubuntu 24.04), Python
3.12.9, PyTorch 2.6.0+cu124** — no estimates.

## Model inference only (`benchmarks/benchmark_models.py`)

MODNet `predict_alpha` on one real 720×1280 demo frame (inference long
edge 768, FP32, CUDA; 3 warmup frames excluded, 30 timed frames):

| Metric | Measured |
|---|---|
| Time per frame | **38.3 ms** |
| Inference rate | **26.1 fps** |
| Peak VRAM (`torch.cuda.max_memory_allocated`) | **219 MB** |

(An earlier Task 4 comparison measured 35.1 ms/frame for the same
checkpoint — same order, run-to-run jitter.)

## Full pipeline (`auto-selftape benchmark --frames 60`, `benchmarks/benchmark_pipeline.py`)

720×1280@25 input, `cinematic` look, CUDA, diagnostics off:

| Metric | Measured |
|---|---|
| Frames processed | 60 |
| Elapsed | 19.7–20.0 s |
| **Processed fps** | **≈ 3.0 fps** (~330 ms/frame end-to-end) |
| Mask variation (refined) | 0.0125 (first 60 frames) |
| Empty-mask ratio | 0.0 |

## Full demo clip (`bash scripts/run_demo.sh`)

The complete 20.92 s / 523-frame Pexels clip at 720×1280:

| Metric | Measured |
|---|---|
| Frames processed | 523 |
| Pipeline elapsed (report) | 159.9 s (**3.27 fps**) |
| Refined mask variation | 0.009205 |
| Stabilized mask variation | 0.007116 (−22.7% vs refined) |
| Empty-mask ratio | 0.0 |
| Fallbacks | none |

## Interpretation

End-to-end throughput (~3 fps) is dominated **not** by MODNet
(~38 ms/frame) but by the per-frame procedural lighting/compositing in
`apply_look` at full 720×1280 resolution plus video encode/decode.
Optimisation headroom therefore sits in the lighting stage (or in
processing at reduced resolution), not in the model. CPU-only runs are
supported via the same fallback policy but were not benchmarked here —
expect them to be substantially slower.

Reproduce:

```bash
python benchmarks/benchmark_models.py --frames 30
python benchmarks/benchmark_pipeline.py --frames 60
auto-selftape benchmark --frames 60
```
