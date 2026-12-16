"""Deterministic prompt -> ``LookConfig`` parser (Task 7).

Natural-language prompts are mapped onto a validated ``LookConfig`` by a
fixed keyword/number rule table only — no LLM and no generative model is
involved, and prompt text is never passed downstream. The full table is
documented in ``docs/PROMPT_GUIDE.md``; this module implements exactly
that table.

Highlights (see the guide for the complete EN/ES/IT lists):
- Matching is case- and accent-insensitive (Unicode NFD accent stripping
  + lower-casing), so ``intensidad``/``intensità``/``cálida`` all match.
- Preset words start from ``load_preset(...)`` instead of ``base``, then
  explicit adjustments apply on top. Among several *specific* preset
  words the last occurrence wins (+ warning); the generic word
  ``professional`` (incl. ES/IT ``profesional``/``professionale``) is weak
  and only applies when no specific preset word is present — this is
  what makes the spec §4 prompt ("look cinematografico professionale")
  resolve to ``cinematic``. A preset word adjacent to an intensity word
  (``dramatic intensity``, ``intensità drammatica``) is an intensity
  descriptor, not a preset selection, and is excluded.
- Subject-preservation and background phrases ("keep the face
  unchanged", "mantén el rostro", "sfondo: studio grigio") are
  recognised no-ops for the whole ``LookConfig``: the parser never
  alters preservation behaviour, never selects a background, and warm/
  cool words inside a background clause do not shift kelvin (they only
  count in lighting clauses).
- Anything unrecognised is kept out of the config and reported in
  ``warnings`` (fragment truncated to ~60 chars), never passed on.
"""

import re
import unicodedata

from auto_selftape_agent.config import load_preset
from auto_selftape_agent.lighting.config import LookConfig

__all__ = ["parse_prompt_with_warnings", "prompt_to_look_config"]


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lower-case and strip accents via Unicode NFD decomposition."""
    decomposed = unicodedata.normalize("NFD", text)
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return without_accents.lower().replace("’", "'").replace("‘", "'")


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """Word tokens of normalised text as ``(token, start, end)`` triples."""
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[a-z0-9]+", text)]


def _token_set(text: str) -> set[str]:
    return {tok for tok, _, _ in _tokens(text)}


def _word_pattern(phrase: str) -> str:
    return r"\b" + re.escape(phrase).replace("\\ ", r"\s+") + r"\b"


def _contains(text: str, phrase: str) -> bool:
    return re.search(_word_pattern(phrase), text) is not None


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


# --------------------------------------------------------------------------
# Keyword tables (documented in docs/PROMPT_GUIDE.md)
# --------------------------------------------------------------------------

# token -> preset name
_PRESET_TOKENS: dict[str, str] = {}
for _preset, _words in {
    "cinematic": ("cinematic", "cinematografico", "cinematografica"),
    "dramatic": ("dramatic", "dramatica", "dramatico", "drammatica", "drammatico"),
    "natural": ("natural", "naturale"),
    "professional": ("professional", "profesional", "professionale"),
    "audition": ("audition", "audicion", "audizione"),
}.items():
    for _word in _words:
        _PRESET_TOKENS[_word] = _preset

_INTENSITY_WORDS = {"intensity", "intensidad", "intensita", "level", "nivel", "livello"}

# token -> light_direction value
_DIRECTION_TOKENS: dict[str, str] = {}
for _direction, _words in {
    "left": ("left", "izquierda", "esquerra", "esquerda", "sinistra"),
    "right": ("right", "derecha", "dreita", "direita", "destra"),
    # "central/centrale" (adjectives) mean frontal; bare "center/centro" nouns
    # do NOT (they usually describe a spotlight position, e.g. "spotlight in
    # the center" / "spotlight al centro"). The noun phrase "center light"
    # is handled separately below.
    "frontal": ("frontal", "front", "fronte", "central", "centrale"),
    "high": ("high", "alto", "alta", "arriba"),
}.items():
    for _word in _words:
        _DIRECTION_TOKENS[_word] = _direction

_VERY_WARM_PHRASES = (
    "very warm",
    "muy calida",
    "muy calido",
    "muy caliente",
    "molto calda",
    "molto caldo",
    "muito quente",
)
_WARM_WORDS = ("warm", "calida", "calido", "calda", "caldo", "quente", "caliente")
_VERY_COOL_PHRASES = (
    "very cool",
    "very cold",
    "muy fria",
    "muy frio",
    "muy fresca",
    "molto fredda",
    "molto freddo",
    "muito fria",
    "muito frio",
)
_COOL_WORDS = ("cool", "cold", "fria", "frio", "fredda", "freddo")

KELVIN_MIN = 3200
KELVIN_MAX = 9000

_SOFT_KEY_WORDS = {"soft", "suave", "morbida", "morbido", "ligera", "ligero", "leggera", "leggero"}
_STRONG_KEY_WORDS = {"strong", "hard", "fuerte", "forte"}
_KEY_TOKENS = {"key", "principal", "principale", "chiave", "main"}
_LIGHT_TOKENS = {"light", "luz", "luce", "llum"}
_FILL_TOKENS = {"fill", "relleno", "riempimento"}
_DELICATE_WORDS = {
    "delicate",
    "delicada",
    "delicado",
    "delicata",
    "delicato",
    "suave",
    "soft",
    "ligera",
    "ligero",
    "leggera",
    "leggero",
    "morbida",
    "morbido",
}
_SUBTLE_WORDS = {
    "subtle",
    "discreet",
    "discreta",
    "discreto",
    "slight",
    "ligera",
    "ligero",
    "leggera",
    "leggero",
    "lieve",
    "leve",
    "suave",
    "delicate",
    "delicada",
    "delicado",
    "delicata",
    "delicato",
    "morbida",
    "morbido",
}
_SLIGHT_WORDS = {"slight", "leve", "ligero", "ligera", "leggero", "leggera", "lieve"}
_SHADOW_TOKENS = {"shadow", "ombra", "sombra"}
_SHADOW_SOFT_WORDS = {"soft", "suave", "morbida", "morbido"}
_SHADOW_STRONG_WORDS = {"strong", "marcata", "marcado", "fuerte", "forte", "intensa", "intenso"}
_VIGNETTE_TOKENS = {"vignette", "vineta", "vignettatura", "vignetting"}
_BACKGROUND_TOKENS = {"background", "fondo", "sfondo", "studio", "backdrop", "fundo"}
_PRESERVE_NOUNS = {
    "face",
    "rostro",
    "cara",
    "volto",
    "person",
    "persona",
    "performance",
    "subject",
    "sujeto",
    "soggetto",
    "expression",
    "expresion",
    "movimiento",
}
_PRESERVE_VERBS = {
    "keep",
    "mantieni",
    "manten",
    "mantenga",
    "conserva",
    "conservare",
    "preserva",
    "preservare",
    "preserve",
}
_NEGATION_TOKENS = {"non", "no", "not"}
_CHANGE_VERBS = {
    "modificare",
    "cambiare",
    "cambies",
    "cambiar",
    "change",
    "modify",
    "modificar",
    "modifichi",
}

_PERCENT_RE = re.compile(r"(-?\d{1,3})\s*%")
_LABELLED_RE = re.compile(
    r"\b(?:intensity|intensidad|intensita)\b(?:\s+\w+){0,2}?\s*[:=]?\s*(-?\d{1,3})\b"
)


def _negated(norm: str, concept_pattern: str) -> bool:
    """True if a negation token precedes the concept within ~3 words."""
    pattern = r"\b(?:no|sin|senza|without)\b(?:\s+\w+){0,3}?\s+\b(?:" + concept_pattern + r")\b"
    return re.search(pattern, norm) is not None


def _is_preservation_clause(norm: str, tokens: set[str]) -> bool:
    if not (tokens & _PRESERVE_NOUNS):
        return False
    if tokens & _PRESERVE_VERBS:
        return True
    if tokens & _NEGATION_TOKENS and tokens & _CHANGE_VERBS:
        return True
    return "do not change" in norm or "don't change" in norm or "dont change" in norm


# Single spotlight concept: the one-word and two-word spellings are the
# same concept for presence, negation, slight-handling and recognition.
_SPOTLIGHT_PATTERN = r"spotlight|spot\s+light"


def _is_spotlight_clause(cnorm: str, ctokens: set[str]) -> bool:
    """True if the (normalised) clause mentions spotlight / spot light."""
    return "spotlight" in ctokens or _contains(cnorm, "spot light")


def _is_background_clause(cnorm: str, ctokens: set[str]) -> bool:
    """True if the clause is a background descriptor (recognised no-op)."""
    return bool(ctokens & _BACKGROUND_TOKENS)


def _has_key_context(cnorm: str, tokens: set[str]) -> bool:
    """Clause talks about the key/principal light (not fill/shadow/etc.).

    Fill clauses and rim/spotlight clauses are not key context unless an
    explicit key token (``key``/``principal``/``principale``/``chiave``/
    ``main``) is present — so ``soft rim light`` and ``spot light
    leggero`` never soften/strengthen the key, while ``soft key light``
    still does.
    """
    if tokens & _FILL_TOKENS and not (tokens & _KEY_TOKENS):
        return False
    rim_or_spot = bool(tokens & {"rim", "contorno"}) or _is_spotlight_clause(cnorm, tokens)
    if rim_or_spot and not (tokens & _KEY_TOKENS):
        return False
    return bool(tokens & _KEY_TOKENS) or bool(tokens & _LIGHT_TOKENS)


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def parse_prompt_with_warnings(
    prompt: str, base: LookConfig, *, lock_preset: bool = False
) -> tuple[LookConfig, list[str]]:
    """Parse ``prompt`` on top of ``base``; return ``(config, warnings)``.

    The result is always a freshly validated ``LookConfig``; ``base`` is
    never mutated. Empty/whitespace prompts return a copy of ``base``
    with no warnings.

    With ``lock_preset=True`` (used by ``agent.build_look``/``run_job``
    when an explicit ``preset`` argument was given) a preset word in the
    prompt does NOT switch the starting preset: explicit preset argument
    outranks prompt preset word, while all other prompt adjustments
    still apply on top of ``base``.
    """
    warnings: list[str] = []

    if prompt is None or not str(prompt).strip():
        return LookConfig.model_validate(base.model_dump()), warnings

    norm = _normalize(str(prompt))
    tokens = _tokens(norm)
    token_values = [tok for tok, _, _ in tokens]
    # Clause segmentation shared by warmth exclusion and the clause rules.
    fragments = [frag.strip() for frag in re.split(r"[.;?\n]+", str(prompt)) if frag.strip()]

    # --- preset selection -------------------------------------------------
    occurrences: list[tuple[int, str, str, bool]] = []  # pos, preset, token, weak
    for idx, (tok, start, _end) in enumerate(tokens):
        preset = _PRESET_TOKENS.get(tok)
        if preset is None:
            continue
        neighbours = {
            token_values[idx - 1] if idx > 0 else "",
            token_values[idx + 1] if idx + 1 < len(token_values) else "",
        }
        if neighbours & _INTENSITY_WORDS:
            # "dramatic intensity" / "intensità drammatica": intensity
            # descriptor, not a preset selection.
            continue
        occurrences.append((start, preset, tok, preset == "professional"))

    strong = [o for o in occurrences if not o[3]]
    weak = [o for o in occurrences if o[3]]
    chosen_preset: str | None = None
    if strong:
        chosen_preset = strong[-1][1]  # last occurrence wins
        if len(strong) > 1:
            found = ", ".join(o[2] for o in strong)
            warnings.append(
                f"Multiple preset words found ({found}); using '{chosen_preset}' "
                "(last occurrence wins)"
            )
    elif weak:
        chosen_preset = "professional"
    # Weak "professional" next to a specific preset is ignored silently:
    # it is the generic adjective in e.g. "look cinematografico
    # professionale" (spec §4), which must resolve to cinematic.

    start_config = load_preset(chosen_preset) if (chosen_preset and not lock_preset) else base
    values = start_config.model_dump()
    updates: dict[str, object] = {}

    def _set(field: str, value: object) -> None:
        updates[field] = value
        values[field] = value  # type: ignore[assignment]

    # --- dramatic intensity ----------------------------------------------
    intensity_matches: dict[int, int] = {}  # digit-span start -> value
    for match in _PERCENT_RE.finditer(norm):
        intensity_matches[match.start(1)] = int(match.group(1))
    for match in _LABELLED_RE.finditer(norm):
        intensity_matches.setdefault(match.start(1), int(match.group(1)))
    if intensity_matches:
        raw = intensity_matches[max(intensity_matches)]  # last mention wins
        clamped = int(_clamp(raw, 0, 100))
        if clamped != raw:
            warnings.append(f"Intensity {raw} clamped to {clamped} (allowed 0..100)")
        _set("dramatic_intensity", clamped)

    # --- light direction (last word wins) --------------------------------
    direction_hits = [
        (start, _DIRECTION_TOKENS[tok]) for tok, start, _ in tokens if tok in _DIRECTION_TOKENS
    ]
    # "center light" / "centre light" (noun phrase) also means frontal.
    for phrase in ("center light", "centre light"):
        for match in re.finditer(_word_pattern(phrase), norm):
            direction_hits.append((match.start(), "frontal"))
    if direction_hits:
        _set("light_direction", max(direction_hits)[1])

    # --- colour-temperature warmth steps ---------------------------------
    def _mask_phrases(text: str, phrases: tuple[str, ...]) -> tuple[str, int]:
        chars = list(text)
        count = 0
        for phrase in phrases:
            for match in re.finditer(_word_pattern(phrase), text):
                count += 1
                for i in range(match.start(), match.end()):
                    if chars[i] != " ":
                        chars[i] = " "
        return "".join(chars), count

    # Warm/cool words inside background clauses never shift kelvin:
    # background descriptors are recognised no-ops for the whole config.
    warmth_parts: list[str] = []
    for fragment in fragments:
        cnorm = _normalize(fragment)
        if not _is_background_clause(cnorm, _token_set(cnorm)):
            warmth_parts.append(cnorm)
    warmth_text = " . ".join(warmth_parts)  # " . " blocks cross-clause phrases
    masked, n_very_warm = _mask_phrases(warmth_text, _VERY_WARM_PHRASES)
    masked, n_very_cool = _mask_phrases(masked, _VERY_COOL_PHRASES)
    # count occurrences (not just presence) on the masked text
    masked_token_list = [tok for tok, _, _ in _tokens(masked)]
    n_warm = sum(1 for tok in masked_token_list if tok in _WARM_WORDS)
    n_cool = sum(1 for tok in masked_token_list if tok in _COOL_WORDS)
    kelvin_delta = -800 * n_very_warm - 400 * n_warm + 800 * n_very_cool + 400 * n_cool
    if kelvin_delta:
        raw_kelvin = int(values["color_temperature_kelvin"]) + kelvin_delta
        clamped_kelvin = int(_clamp(raw_kelvin, KELVIN_MIN, KELVIN_MAX))
        if clamped_kelvin != raw_kelvin:
            warnings.append(
                f"Colour temperature {raw_kelvin} K clamped to {clamped_kelvin} K "
                f"(allowed {KELVIN_MIN}..{KELVIN_MAX})"
            )
        _set("color_temperature_kelvin", clamped_kelvin)

    # --- clause-level concepts (key/fill/shadow/rim/spotlight/vignette) --
    soft_key = strong_key = fill_delicate = False
    rim_subtle = shadow_soft = shadow_strong = False
    spotlight_slight = vignette_slight = False
    rim_present = spotlight_present = vignette_present = False

    for fragment in fragments:
        cnorm = _normalize(fragment)
        ctokens = _token_set(cnorm)

        if ctokens & {"rim", "contorno"}:
            rim_present = True
            if ctokens & _SUBTLE_WORDS:
                rim_subtle = True
        if _is_spotlight_clause(cnorm, ctokens):
            spotlight_present = True
            if ctokens & _SLIGHT_WORDS:
                spotlight_slight = True
        if ctokens & _VIGNETTE_TOKENS:
            vignette_present = True
            if ctokens & _SLIGHT_WORDS:
                vignette_slight = True
        if ctokens & _SHADOW_TOKENS:
            if ctokens & _SHADOW_SOFT_WORDS:
                shadow_soft = True
            if ctokens & _SHADOW_STRONG_WORDS:
                shadow_strong = True
        if _has_key_context(cnorm, ctokens):
            if ctokens & _SOFT_KEY_WORDS:
                soft_key = True
            if ctokens & _STRONG_KEY_WORDS:
                strong_key = True
        if ctokens & _FILL_TOKENS and ctokens & _DELICATE_WORDS:
            fill_delicate = True

    # --- key / fill --------------------------------------------------------
    if soft_key:
        _set(
            "key_light_strength",
            round(_clamp(float(values["key_light_strength"]) * 0.8, 0.0, 1.0), 4),
        )
    if strong_key:
        _set(
            "key_light_strength",
            round(_clamp(float(values["key_light_strength"]) * 1.25, 0.0, 1.0), 4),
        )
    if fill_delicate:
        _set(
            "fill_light_strength",
            round(_clamp(float(values["fill_light_strength"]) * 0.8, 0.0, 1.0), 4),
        )

    # --- rim (negation > subtle > mention) --------------------------------
    if _negated(norm, r"rim|contorno"):
        _set("rim_light_strength", 0.0)
    elif rim_present:
        if rim_subtle:
            _set("rim_light_strength", 0.08)
        else:
            _set("rim_light_strength", max(float(values["rim_light_strength"]), 0.15))

    # --- shadow (negation > soft/strong) ----------------------------------
    if _negated(norm, r"shadow|ombra|sombra"):
        _set("shadow_opacity", 0.0)
    else:
        if shadow_soft:
            _set("shadow_blur", max(int(values["shadow_blur"]), 18))
        if shadow_strong:
            _set("shadow_opacity", max(float(values["shadow_opacity"]), 0.40))

    # --- spotlight / vignette (negation > slight > mention) ---------------
    if _negated(norm, _SPOTLIGHT_PATTERN):
        _set("spotlight_strength", 0.0)
    elif spotlight_present:
        if spotlight_slight:
            _set("spotlight_strength", 0.15)
        else:
            _set("spotlight_strength", max(float(values["spotlight_strength"]), 0.15))

    if _negated(norm, r"vignette|vineta|vignettatura|vignetting"):
        _set("vignette_strength", 0.0)
    elif vignette_present:
        if vignette_slight:
            _set("vignette_strength", 0.10)
        else:
            _set("vignette_strength", max(float(values["vignette_strength"]), 0.15))

    # --- unrecognised fragments -------------------------------------------
    for fragment in fragments:
        cnorm = _normalize(fragment)
        ctokens = _token_set(cnorm)
        recognised = (
            bool(ctokens & _PRESET_TOKENS.keys())
            or bool(ctokens & _DIRECTION_TOKENS.keys())
            or bool(ctokens & (set(_WARM_WORDS) | set(_COOL_WORDS)))
            or any(_contains(cnorm, p) for p in _VERY_WARM_PHRASES + _VERY_COOL_PHRASES)
            or _PERCENT_RE.search(cnorm) is not None
            or _LABELLED_RE.search(cnorm) is not None
            or (
                _has_key_context(cnorm, ctokens)
                and bool(ctokens & (_SOFT_KEY_WORDS | _STRONG_KEY_WORDS))
            )
            or bool(ctokens & _FILL_TOKENS)
            or "rim" in ctokens
            or "contorno" in ctokens
            or bool(ctokens & _SHADOW_TOKENS)
            or _is_spotlight_clause(cnorm, ctokens)
            or bool(ctokens & _VIGNETTE_TOKENS)
            or _is_background_clause(cnorm, ctokens)
            or _is_preservation_clause(cnorm, ctokens)
        )
        if not recognised:
            snippet = fragment.strip()
            if len(snippet) > 60:
                snippet = snippet[:57] + "..."
            warnings.append(f"Unrecognised instruction ignored: '{snippet}'")

    # --- validated result ---------------------------------------------------
    copied = start_config.model_copy(update=updates)
    result = LookConfig.model_validate(copied.model_dump())
    return result, warnings


def prompt_to_look_config(prompt: str, base: LookConfig) -> LookConfig:
    """Parse ``prompt`` on top of ``base`` (pinned single-return API).

    Deterministic rules only; equivalent to
    ``parse_prompt_with_warnings(prompt, base)[0]``.
    """
    return parse_prompt_with_warnings(prompt, base)[0]
