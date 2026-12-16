# Lighting System

> **Stub (Task 6).** This document records the procedural lighting contract
> shipped with Task 6: parameters, exact formulas, application order, and
> the identity-at-zero properties. Task 8 expands this file into the full
> user-facing guide (preset recipes, prompt mapping examples). The prompt
> parser (Task 7) maps words onto exactly these parameters — never onto a
> generative model.

## Parameters (`LookConfig`, `src/auto_selftape_agent/lighting/config.py`)

| Parameter | Type | Range | Default (professional) | Meaning |
|---|---|---|---|---|
| `preset` | str | preset name | `professional` | Named base values (YAML in `config/presets/`) |
| `dramatic_intensity` | int | 0–100 | 35 | Scales key/shadow/spotlight/vignette (see below) |
| `key_light_strength` | float | 0–1 | 0.55 | Directional key gradient over the subject |
| `fill_light_strength` | float | 0–1 | 0.30 | Uniform soft lift over the subject |
| `rim_light_strength` | float | 0–1 | 0.10 | Warm rim on the subject edge band |
| `shadow_opacity` | float | 0–1 | 0.25 | Cast-shadow darkness on the background |
| `shadow_blur` | int | ≥ 0 px | 12 | Gaussian blur of the cast shadow |
| `spotlight_strength` | float | 0–1 | 0.15 | Radial centre brightening of the background |
| `vignette_strength` | float | 0–1 | 0.10 | Radial corner darkening of the background |
| `color_temperature_kelvin` | int | > 0 K | 5600 | Colour temperature; 5600 K is neutral |
| `light_direction` | enum | `left`/`right`/`frontal`/`high` | `left` | Direction key, rim and shadow offset follow |
| `background_blur` | float | 0–1 | 0.0 | Gaussian blur applied to the background |
| `subject_color_match` | float | 0–1 | 0.0 | Pull subject mean colour toward bg ambient |
| `edge_background_blend` | float | 0–1 | 0.5 | Blend soft matte-edge pixels toward the chosen background colour (no bright fringe); rim tint also adapts toward the background |

Presets (`config/presets/*.yaml`, loaded via
`auto_selftape_agent.config.load_preset`): `natural`, `professional`
(initial default), `cinematic` (demo), `dramatic`, `audition`.

## `apply_look` order

`lighting.apply_look(frame, background, alpha, look)` processes one frame in
exactly this order:

1. **Effective look** — dramatic scaling (below) produces the strengths used.
2. **Shadow** on the background (`lighting.shadows.apply_shadow`): the matte
   shifted opposite the light direction by `round(4 + 12·opacity)` px,
   Gaussian-blurred (`sigma = shadow_blur/2`), darkening masked by
   `(1 − alpha)` so the subject area is never double-darkened.
3. **Spotlight** on the background: factor `1 + 0.35·s·exp(−r²/(2·0.42²))`.
4. **Vignette** on the background: factor `1 − 0.5·s·r²`
   (`r` = normalised radial coordinate, 0 centre → 1 corners).
5. **Background blur**: Gaussian, radius `15·strength` px (`sigma = radius/2`).
6. **Composite**: exact alpha blend `round(alpha·fg + (1−alpha)·bg)`.
7. **Subject colour match**: subject mean pulled toward the background
   ambient mean, per-channel shift capped at ±40 levels × strength,
   applied weighted by alpha.
8. **Key/fill** over the subject: factor `1 + alpha·0.35·key·u` plus a fill
   lift of `alpha·fill·0.12·255` levels; `u` is the directional coordinate
   for `light_direction` (full effect ≤ ±35% luminance).
9. **Colour temperature**: kelvin gains blended through the matte.
10. **Rim light**: warm addition `(80, 42, 14)·strength·dir_factor` on the
    soft edge band intersected with `alpha ≥ 0.5` (just inside the subject).

## Dramatic scaling

One formula, applied to key, shadow opacity, spotlight and vignette only:

```
f = 0.5 + dramatic_intensity / 100        # 0.50 @ 0, 1.00 @ 50, 1.50 @ 100
effective = clamp(base_strength × f, 0, 1)
```

Fill, rim, background blur, colour match, kelvin and direction are not
scaled. Because `f` increases monotonically with intensity, the key-light
effect is monotonic in `dramatic_intensity` (100 ≥ 35 ≥ 0) for fixed other
parameters. Preset YAML values are the bases this scaling applies to.

## Colour temperature approximation

`kelvin_to_gains(k)` with `t = (5600 − k)/1000` (positive = warmer than
neutral): `R = 1 + 0.05t`, `G = 1 + 0.01t`, `B = 1 − 0.08t`, each clamped to
[0.5, 1.5]. At exactly 5600 K the gains are `(1.0, 1.0, 1.0)` — an exact
identity. Documented linear approximation, not a Planckian locus lookup.

## Identity-at-zero properties (pinned, tested)

Every strength set to 0 (and kelvin 5600) makes its step an exact,
byte-equal no-op on its input — no library call is allowed to blur/round at
zero strength. Consequently `apply_look` with all-zero strengths returns
exactly `composite(frame, bg, alpha)`, and with `alpha ≡ 1` returns the
original subject pixels exactly. `composite` itself: `alpha ≡ 0` → background
exact, `alpha ≡ 1` → foreground exact.

## Background sources

- `generate_default_studio(w, h, path, variant="grey")`
  (`compositing.background`): deterministic original procedural studios at any
  resolution — `grey` (dark charcoal textured, soft centre light, texture
  concentrated at the edges) and `cream` (warm cream-white darkening toward
  the sides); identical bytes for identical size+variant. Ready-made
  1920×1080 renders are committed in `assets/backgrounds/`.
- `load_background_image(path, (w, h))` / `iter_background(path, size, fps, duration)`:
  cover centre-crop fit (never stretched). Videos resample to constant fps
  by previous-frame-hold stepping (`floor(i · src_fps/fps)`), loop when shorter
  than the requested duration, trim when longer; the frame count is always
  exactly `ceil(fps · duration)`.

## Prompt mapping (summary — see PROMPT_GUIDE.md)

`lighting.prompt_parser` maps natural language onto exactly the
`LookConfig` parameters above — deterministically, no LLM/generative
model. Headline rules (full rule table + worked IT/EN/ES examples in
[`PROMPT_GUIDE.md`](PROMPT_GUIDE.md)):

- A preset word (`cinematic`, `dramatic`, …) in the prompt replaces the
  base look entirely; explicit adjustments then apply on top.
- Direction words set `light_direction` (`left`/`right`/`frontal`/`high`).
- Warm/cool words shift `color_temperature_kelvin` accumulatively
  (descriptors of the *background* alone never shift kelvin).
- Key/fill/rim/shadow/spotlight/vignette phrases adjust the matching
  strengths; negations (`no rim`) win over positive mentions.
- Intensity phrases set `dramatic_intensity` (0–100, clamped with a
  warning); `--intensity` on the CLI overrides it after the prompt.
- Unrecognised instructions are dropped with a warning recorded in the
  run report — prompt text itself is never passed downstream.
