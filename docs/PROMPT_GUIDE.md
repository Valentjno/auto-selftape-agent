# Prompt Guide — natural-language looks (`prompt → LookConfig`)

Prompts are parsed into a validated `LookConfig` by **deterministic
keyword/number rules only** (`lighting/prompt_parser.py`). There is no
LLM, no generative model, and prompt text is never passed downstream:
unrecognised instructions are dropped and reported as warnings, never
forwarded. This document is the complete rule table the parser
implements; the unit tests (`tests/unit/test_prompt_parser.py`) pin it.

```python
from auto_selftape_agent.lighting.prompt_parser import prompt_to_look_config
from auto_selftape_agent.lighting.prompt_parser import parse_prompt_with_warnings
from auto_selftape_agent.agent import build_look

look = prompt_to_look_config("soft key light from the left, warm rim light", base)
look, warnings = parse_prompt_with_warnings(prompt, base)
look = build_look(prompt="cinematic look", preset="natural")  # explicit preset arg wins
```

## Normalisation and general principles

- Matching is **case- and accent-insensitive**: text is lower-cased and
  accents are stripped (Unicode NFD), so `intensidad`, `intensità`,
  `cálida`→`calida`, `Mantén`→`manten` all match the tables below.
- Keywords are matched on **word boundaries** (tokens), never substrings.
- The prompt is split into clauses on `.` `;` `?` and newlines. Clause
  granularity matters for the key/fill/shadow/rim context rules below.
- A clause containing **none** of the recognised triggers (preset,
  direction, warmth, intensity, key/fill/shadow/rim/spotlight/vignette
  concepts, background descriptor, preservation phrase) produces a
  warning `Unrecognised instruction ignored: '<fragment>'` with the
  fragment truncated to ~60 chars, and otherwise changes nothing.
  Empty/whitespace prompts return a copy of the base with no warnings.
- The result is **always re-validated** (`model_copy(update=…)` then
  `LookConfig.model_validate(result.model_dump())`). Out-of-range user
  numbers are clamped with a warning, never an exception. The `base`
  config passed in is never mutated.

## Precedence

1. **Starting point / precedence**: explicit `preset` argument >
   preset word in the prompt > `base` (`run_job` passes the persistent
   `settings.look` here, only when no explicit preset was given) >
   `LookConfig` defaults. For `prompt_to_look_config`, the starting
   point is `base`.
2. **Preset word in the prompt** (below): when no explicit `preset`
   argument locks the look, it replaces the starting point entirely
   with `load_preset(that preset)`, then explicit adjustments in the
   prompt apply on top. With an explicit `preset` argument, other
   prompt adjustments still apply but cannot switch the preset.
3. **Feature negations win** over that feature's other rules
   (`no rim` beats a subtle-rim mention in the same prompt).
4. Within a category with several mentions: **last mention wins** for
   intensity, direction and (specific) presets; warmth shifts
   **accumulate per occurrence**; soft/strong key and delicate fill
   apply **once** however often mentioned.

## Rule table

### Presets

A preset word starts from `load_preset(name)` instead of `base`.
Keywords (after normalisation):

| Preset | EN | ES | IT (and extras) |
|---|---|---|---|
| `cinematic` | `cinematic` | — | `cinematografico`, `cinematografica` |
| `dramatic` | `dramatic` | `dramatica`, `dramatico` | `drammatica`, `drammatico` |
| `natural` | `natural` | `natural` | `naturale` |
| `professional` | `professional` | `profesional` | `professionale` |
| `audition` | `audition` | `audicion` | `audizione` |

Two documented refinements, both needed so intensity descriptions and
the generic word “professional” do not hijack a look:

- **Intensity-adjacent preset words are excluded.** A preset word
  immediately next to an intensity word (`intensity`, `intensidad`,
  `intensita`, `level`, `nivel`, `livello`) belongs to the intensity
  phrase, not to preset selection: `dramatic intensity: 60%` and
  `intensità drammatica: 60%` set the number (below) and do not select
  the `dramatic` preset.
- **`professional` is a weak preset.** It applies only when no specific
  (non-professional) preset word is present; next to one it is silently
  ignored. This is what makes the spec §4 prompt
  “look cinematografico **professionale**” resolve to `cinematic`
  (professional is the generic adjective there), while a prompt saying
  just “professional look” / “look professionale” still selects
  `professional`.

If several **specific** preset words occur, the **last occurrence
wins** and a warning lists the words found, e.g.
`Multiple preset words found (natural, cinematic); using 'cinematic' …`.

### Dramatic intensity

Two number forms (last mention in the prompt wins):

- `(-?\d{1,3})\s*%` — e.g. `60%`, `150%`;
- a labelled number: `(intensity|intensidad|intensita)` followed by up
  to two filler words, an optional `:`/`=`, and `(-?\d{1,3})` — e.g.
  `intensity 45`, `intensidad: 60`, `intensity level 70`,
  `intensita drammatica: 60`.

Effect: sets `dramatic_intensity`. Values below 0 or above 100 are
**clamped to 0..100 with a warning** (`Intensity 150 clamped to 100 …`);
parsing user text never raises.

### Light direction → `light_direction`

Direction words win wherever they occur, regardless of the surrounding
noun (`key light from the left`, `luz principal desde la izquierda`,
`luce chiave da sinistra` all map via the direction word). The adjectives `central`/`centrale` and the
phrases `center light`/`centre light` also mean frontal — a bare
`center`/`centro` does not (in “spotlight al centro” it describes the
spotlight's position, not the key light). Last word wins.

| Direction | Words |
|---|---|
| `left` | `left`, `izquierda`, `esquerra`, `esquerda`, `sinistra` |
| `right` | `right`, `derecha`, `dreita`, `direita`, `destra` |
| `frontal` | `frontal`, `front`, `fronte` |
| `high` | `high`, `alto`, `alta`, `arriba` (covers IT `in alto`) |

### Colour-temperature warmth → `color_temperature_kelvin`

Shifts are applied per occurrence on top of the starting kelvin, then
clamped to **3200..9000 K** (warning when clamped). “Very …” phrases are
masked first so they are not double-counted as single warm/cool words.
Warm/cool words inside a **background clause** (a clause containing a
background token — see Recognised no-ops below) are **excluded** from
the delta: `background: warm grey studio` alone changes nothing, while
a warm word in a lighting clause (`rim light calda`) counts.

| Phrase/word (EN / ES / IT) | Shift |
|---|---|
| warm single: `warm`, `calida/calido/calda/caldo`, `quente`, `caliente` | **−400 K each** |
| very warm: `very warm`, `muy calida/calido/caliente`, `molto calda/caldo`, `muito quente` | **−800 K each** |
| cool single: `cool`, `cold`, `fria/frio`, `fredda/freddo` | **+400 K each** |
| very cool: `very cool/very cold`, `muy fria/frio/fresca`, `molto fredda/freddo`, `muito fria/frio` | **+800 K each** |

Example: `very warm` on the 5600 K default → 4800 K; `warm` twice → 4800 K.

### Key light softness/strength

Clause-level rules: the clause must talk about the key/principal light
(explicit tokens `key`, `principal`, `principale`, `chiave`, `main`, or
a light token `light`/`luz`/`luce`/`llum`). Fill clauses and
rim/spotlight clauses without an explicit key token are **not** key
context, so `soft rim light` and `spot light leggero` never
soften/strengthen the key, while `soft key light` still does; soft
words in a pure shadow clause likewise do not soften the key.

| Trigger in a key-light clause | Effect (applied once, rounded to 4 dp, clamped 0..1) |
|---|---|
| soft words: `soft`, `suave`, `morbida/morbido`, `ligera/ligero`, `leggera/leggero` (incl. `soft key`) | `key_light_strength × 0.8` |
| strong words: `strong`, `hard`, `fuerte`, `forte` (incl. `strong/hard key`, `key fuerte`) | then `key_light_strength × 1.25`, clamped ≤ 1 |

Fill light is separate: a clause with a fill token (`fill`, `relleno`,
`riempimento`) and a delicate word (`delicate`, `delicata/delicado`,
`suave`, `soft`, `ligera/ligero`, `leggera/leggero`, `morbida/morbido`)
applies `fill_light_strength × 0.8` once. `fill light delicata`,
`delicate fill`, `relleno suave` are the canonical forms. If fill is
not mentioned it is unchanged.

### Rim light

Concepts: `rim` (incl. `rim light`), `contorno` (`luz de contorno`,
`luce di contorno`).

| Form | Effect |
|---|---|
| negation (`no rim`, `sin rim`, `senza rim`, `no rim light`, … within 3 words before the concept) | `rim_light_strength = 0.0` |
| subtle word in the same clause (`subtle`, `discreet`, `discreta/discreto`, `slight`, `ligera/ligero`, `leggera/leggero`, `lieve`, `leve`, `suave`, `delicata/delicado/delicate`, `morbida/morbido`) | `rim_light_strength = 0.08` exactly |
| mentioned otherwise | `rim_light_strength = max(current, 0.15)` |

### Shadow

Concepts: `shadow` / `ombra` / `sombra`, judged per clause.

| Form | Effect |
|---|---|
| negation (`no shadow`, `sin sombra`, …) | `shadow_opacity = 0.0` (wins over the rows below) |
| soft word in a shadow clause (`soft`, `suave`, `morbida/morbido`) — `soft shadow`, `ombra morbida`, `sombra suave` | `shadow_blur = max(current, 18)` |
| strong word in a shadow clause (`strong`, `marcata/marcado`, `fuerte`, `forte`, `intensa/intenso`) — `strong shadow`, `ombra marcata` | `shadow_opacity = max(current, 0.40)` |

### Spotlight and vignette

Concepts: `spotlight` / `spot light` (one concept everywhere —
presence, negation, slight handling and clause recognition);
`vignette` / `vineta` / `vignettatura` / `vignetting`.

| Form | Spotlight | Vignette |
|---|---|---|
| negation (`no spotlight`, `no spot light`, `sin spotlight`, `no vignette`, …) | `0.0` | `0.0` |
| slight word in the same clause (`slight`, `leve`, `ligero/ligera`, `leggero/leggera`, `lieve`) | exactly `0.15` | exactly `0.10` |
| mentioned otherwise | `max(current, 0.15)` | `max(current, 0.15)` |

### Recognised no-ops: background descriptors and preservation

These clauses are recognised (no warning) but change **nothing** in the
`LookConfig` — the parser never selects a background and never alters
subject-preservation behaviour (there is deliberately no such
`LookConfig` field; preservation is a pipeline guarantee):

- Background descriptors: clauses containing `background`, `fondo`,
  `sfondo`, `studio`, `backdrop`, `fundo` — e.g. `Sfondo: studio
  grigio`, `background: grey studio`, `fondo gris`.
- Preservation phrases: a clause naming the face/person/performance
  (`face`, `rostro`, `cara`, `volto`, `person`, `persona`,
  `performance`, `subject`, `sujeto`, `soggetto`, `expression`,
  `expresion`, `movimiento`) together with a preservation verb
  (`keep`, `mantieni/manten/mantenga`, `conserva/conservare`,
  `preserva/preservare`, `preserve`) or a negated change verb
  (`non modificare`, `non cambiare`, `no cambies`, `do not change`,
  `don't change`, …). Examples: “keep the face unchanged”, “mantén el
  rostro original”, “non modificare la persona”, “do not change the
  performance”.

Warm/cool words inside a background clause are excluded from the
kelvin delta (background clauses are no-ops for the whole
`LookConfig`): `background: warm grey studio` and `Sfondo: studio
grigio caldo` alone leave the config — including kelvin — unchanged.
Background *selection* is a CLI/settings concern
(`settings set background.default_asset …`, `run --background`),
not a prompt concern.

## Worked examples

### Spec §4 prompt (IT) — fully worked

> Crea un look cinematografico professionale. Sfondo: studio grigio
> caldo. Luce principale morbida da sinistra. Fill light delicata. Rim
> light calda e molto discreta. Ombra morbida dietro la persona.
> Spotlight leggero al centro. Intensità drammatica: 60%. Mantieni il
> volto e la persona originali. Non modificare la performance.

| Clause | Rule fired | Effect (from the `cinematic` preset base) |
|---|---|---|
| look cinematografico professionale | preset `cinematografico`; weak `professionale` ignored | start from `load_preset("cinematic")` |
| Sfondo: studio grigio caldo | background clause (recognised no-op; its `caldo` is excluded from kelvin) | — |
| Luce principale morbida da sinistra | soft key (`luce/principale` + `morbida`); direction `sinistra` | key 0.65×0.8 = 0.52; direction `left` |
| Fill light delicata | fill + `delicata` | fill 0.25×0.8 = 0.20 |
| Rim light calda e molto discreta | rim + subtle `discreta`; warm `calda` (lighting clause, counts) | rim = 0.08; kelvin −400 (→ 5200 total) |
| Ombra morbida … | shadow + `morbida` | `shadow_blur = max(16, 18) = 18` |
| Spotlight leggero … | spotlight + slight `leggero` | spotlight = 0.15 exactly |
| Intensità drammatica: 60% | percent number; `drammatica` excluded as intensity-adjacent | `dramatic_intensity = 60` |
| Mantieni il volto … / Non modificare la performance | preservation phrases | recognised no-ops |

Result: `preset="cinematic"`, `dramatic_intensity=60`,
`light_direction="left"`, `rim_light_strength=0.08`,
`color_temperature_kelvin=5200`, `key_light_strength=0.52`,
`fill_light_strength=0.20`, `shadow_blur=18`, `spotlight_strength=0.15`,
no warnings.

### English equivalent — same outcomes

> Create a professional cinematic look. Background: warm grey studio.
> Soft key light from the left. Delicate fill light. Warm, very subtle
> rim light. Soft shadow behind the person. Slight spotlight in the
> centre. Dramatic intensity: 60%. Keep the face and person unchanged.
> Do not change the performance.

`professional` (weak) yields to `cinematic`; `dramatic intensity` is
the labelled-intensity form with the preset word excluded. Every other
field matches the IT table above (the background `warm` is excluded
from kelvin; only the warm rim clause shifts it, by −400 K → 5200).

### Spanish fragments

- `luz muy cálida desde la derecha. Sombra suave.` → kelvin 5600−800 =
  4800 K, `light_direction="right"`, `shadow_blur=max(current,18)`.
- `luz de contorno muy discreta` → `rim_light_strength=0.08`;
  `sin rim` → `0.0`.
- `mantén el rostro original` → recognised no-op (config unchanged).

## `build_look` precedence examples

| Call | Result |
|---|---|
| `build_look()` | `LookConfig` defaults (`professional`, 35, …) |
| `build_look(preset="cinematic")` | the `cinematic` preset verbatim |
| `build_look(prompt="natural", preset="cinematic")` | `cinematic` — the explicit preset argument overrides the prompt preset word (other prompt adjustments still apply) |
| `build_look(prompt="natural", base=<settings.look>)` | `natural` — the prompt preset word overrides the base/settings look |
| `build_look(prompt="warm light", base=<5900 K look>)` | base unchanged as preset, kelvin 5500 K |

An unknown `preset` argument propagates `load_preset`'s
`FileNotFoundError`/`ValueError`.

## Limitations

- **No background selection in prompts.** Prompts never choose or
  change the replacement background; use `settings set
  background.default_asset <path>` / `background.mode`, or the `run`
  command's `--background` (Task 8). Background *descriptors* in a
  prompt are recognised no-ops for the whole `LookConfig`, including
  their warm/cool words (excluded from the kelvin delta).
- **No free-form semantics beyond this table.** Synonyms not listed
  here (e.g. “moody”, “sunny”, “teleport to the moon”) are ignored with
  a warning; the parser does not guess intent, and there is no LLM
  fallback.
- Context rules are clause-level: a soft/strong word only affects the
  key when it shares a clause with a key/light token, and “slight”
  only affects spotlight/vignette in their own clause. One long
  comma-spliced sentence is one clause.
- Negation is a short pattern (negation token within three words
  before the concept), not general grammar: “rim light: none” or
  “definitely no shadow” rely on the negation token being close —
  `no shadow`/`sin sombra`/`senza rim` are the canonical forms.
- Direction, intensity and specific presets use last-mention-wins;
  warmth accumulates. Contradictory qualifiers for the same feature
  in different clauses resolve by the documented per-feature
  precedence (negation > slight/subtle > mention), not by sentiment.
