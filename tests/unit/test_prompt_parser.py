"""Task 7 prompt-parser + build_look tests (TDD).

These tests pin the documented rule table in ``docs/PROMPT_GUIDE.md``.
Spec §4 example (IT original) must yield the cinematic offset look with
60% intensity, left soft key, subtle warm rim, soft shadow, slight
spotlight, and recognised preservation phrases.
"""

import pytest

from auto_selftape_agent.agent import build_look
from auto_selftape_agent.config import load_preset
from auto_selftape_agent.lighting.config import LookConfig
from auto_selftape_agent.lighting.prompt_parser import (
    parse_prompt_with_warnings,
    prompt_to_look_config,
)

SPEC_IT = (
    "Crea un look cinematografico professionale. Sfondo: studio grigio caldo. "
    "Luce principale morbida da sinistra. Fill light delicata. "
    "Rim light calda e molto discreta. Ombra morbida dietro la persona. "
    "Spotlight leggero al centro. Intensità drammatica: 60%. "
    "Mantieni il volto e la persona originali. Non modificare la performance."
)

SPEC_EN = (
    "Create a professional cinematic look. Background: warm grey studio. "
    "Soft key light from the left. Delicate fill light. "
    "Warm, very subtle rim light. Soft shadow behind the person. "
    "Slight spotlight in the centre. Dramatic intensity: 60%. "
    "Keep the face and person unchanged. Do not change the performance."
)


def test_spec_it_prompt_yields_cinematic_left_soft_warm_subtle_rim():
    base = LookConfig()
    result, warnings = parse_prompt_with_warnings(SPEC_IT, base)

    assert result.preset == "cinematic"
    assert result.dramatic_intensity == 60
    assert result.light_direction == "left"
    # discreta near rim -> exactly 0.08 (above 0, below cinematic 0.20)
    assert result.rim_light_strength == pytest.approx(0.08)
    assert result.rim_light_strength > 0
    # warm occurrences: background clause "studio grigio caldo" excluded;
    # only the rim "calda" counts (-400 from cinematic 5600)
    assert result.color_temperature_kelvin == 5200
    assert result.color_temperature_kelvin < 5600
    # morbida key clause -> cinematic key 0.65 * 0.8, applied once
    assert result.key_light_strength == pytest.approx(0.65 * 0.8)
    # delicata fill -> cinematic fill 0.25 * 0.8
    assert result.fill_light_strength == pytest.approx(0.25 * 0.8)
    # ombra morbida -> blur at least 18 (cinematic base 16)
    assert result.shadow_blur == 18
    # leggero spotlight -> exactly 0.15 (cinematic base 0.25)
    assert result.spotlight_strength == pytest.approx(0.15)
    assert warnings == []


def test_spec_en_prompt_same_key_outcomes():
    result, warnings = parse_prompt_with_warnings(SPEC_EN, LookConfig())

    assert result.preset == "cinematic"
    assert result.dramatic_intensity == 60
    assert result.light_direction == "left"
    assert result.rim_light_strength == pytest.approx(0.08)
    # background "warm grey studio" excluded; only the warm rim counts
    assert result.color_temperature_kelvin == 5200
    assert result.key_light_strength == pytest.approx(0.65 * 0.8)
    assert result.fill_light_strength == pytest.approx(0.25 * 0.8)
    assert result.shadow_blur == 18
    assert result.spotlight_strength == pytest.approx(0.15)
    assert warnings == []


def test_prompt_to_look_config_single_return_matches_parse():
    base = LookConfig()
    assert prompt_to_look_config(SPEC_IT, base) == parse_prompt_with_warnings(SPEC_IT, base)[0]


def test_gibberish_returns_base_plus_warning_and_does_not_mutate_base():
    base = LookConfig()
    snapshot = base.model_dump()
    result, warnings = parse_prompt_with_warnings("asdf qwer zxcv blorp", base)

    assert result == base
    assert warnings
    assert base.model_dump() == snapshot


def test_empty_and_whitespace_prompt_returns_base_no_warnings():
    base = LookConfig(dramatic_intensity=42)
    for prompt in ("", "   ", "\n\t"):
        result, warnings = parse_prompt_with_warnings(prompt, base)
        assert result == base
        assert result is not base
        assert warnings == []


def test_intensity_percent_exact_and_clamped_with_warning():
    base = LookConfig()
    exact, w_exact = parse_prompt_with_warnings("intensity 60%", base)
    assert exact.dramatic_intensity == 60
    assert w_exact == []

    clamped, w_clamped = parse_prompt_with_warnings("dramatic intensity 150%", base)
    assert clamped.dramatic_intensity == 100
    assert any("150" in w and "clamp" in w.lower() for w in w_clamped)


def test_intensity_labelled_without_percent_and_negative_clamp():
    base = LookConfig()
    labelled, _ = parse_prompt_with_warnings("intensity 45", base)
    assert labelled.dramatic_intensity == 45

    negative, warnings = parse_prompt_with_warnings("intensity -5", base)
    assert negative.dramatic_intensity == 0
    assert any("clamp" in w.lower() for w in warnings)


def test_warmth_steps_exact():
    base = LookConfig()  # kelvin 5600
    cases = [
        ("warm light", 5200),
        ("very warm light", 4800),
        ("cool light", 6000),
        ("very cool light", 6400),
        ("luz muy calida", 4800),
        ("luz fria", 6000),
        ("luce molto calda", 4800),
        ("luce fredda", 6000),
    ]
    for prompt, expected in cases:
        result = prompt_to_look_config(prompt, base)
        assert result.color_temperature_kelvin == expected, prompt


def test_warmth_clamps_at_bounds_with_warning():
    low = LookConfig(color_temperature_kelvin=3300)
    result, warnings = parse_prompt_with_warnings("warm", low)
    assert result.color_temperature_kelvin == 3200
    assert any("clamp" in w.lower() for w in warnings)

    high = LookConfig(color_temperature_kelvin=8900)
    result, warnings = parse_prompt_with_warnings("cool", high)
    assert result.color_temperature_kelvin == 9000
    assert any("clamp" in w.lower() for w in warnings)


def test_negations_zero_rim_spotlight_shadow_and_vignette():
    base = LookConfig()
    assert prompt_to_look_config("no rim light", base).rim_light_strength == 0.0
    assert prompt_to_look_config("sin rim", base).rim_light_strength == 0.0
    assert prompt_to_look_config("senza rim", base).rim_light_strength == 0.0
    assert prompt_to_look_config("no spotlight", base).spotlight_strength == 0.0
    assert prompt_to_look_config("sin spotlight", base).spotlight_strength == 0.0
    assert prompt_to_look_config("no shadow", base).shadow_opacity == 0.0
    assert prompt_to_look_config("sin sombra", base).shadow_opacity == 0.0
    assert prompt_to_look_config("no vignette", base).vignette_strength == 0.0


def test_direction_words_es_it_en():
    base = LookConfig()
    cases = [
        ("luz principal desde la izquierda", "left"),
        ("luz principal desde la derecha", "right"),
        ("luce chiave da sinistra", "left"),
        ("luce chiave da destra", "right"),
        ("key light from the left", "left"),
        ("key light from the right", "right"),
        ("light from in alto", "high"),
        ("luz desde arriba", "high"),
        ("frontal light", "frontal"),
        ("llum frontal", "frontal"),
    ]
    for prompt, expected in cases:
        assert prompt_to_look_config(prompt, base).light_direction == expected, prompt


def test_soft_and_strong_key_es_it_en():
    base = LookConfig(key_light_strength=0.5)
    assert prompt_to_look_config("soft key light", base).key_light_strength == pytest.approx(0.4)
    assert prompt_to_look_config("luz principal suave", base).key_light_strength == pytest.approx(
        0.4
    )
    assert prompt_to_look_config("luce chiave morbida", base).key_light_strength == pytest.approx(
        0.4
    )
    # strong clamps at 1.0: 0.9 * 1.25 > 1
    strong_base = LookConfig(key_light_strength=0.9)
    assert prompt_to_look_config("strong key light", strong_base).key_light_strength == 1.0
    assert prompt_to_look_config("luz principal fuerte", base).key_light_strength == pytest.approx(
        0.625
    )


def test_rim_variants():
    base = LookConfig(rim_light_strength=0.10)
    # mentioned, not subtle -> at least 0.15
    assert prompt_to_look_config("rim light", base).rim_light_strength == pytest.approx(0.15)
    assert prompt_to_look_config("luz de contorno", base).rim_light_strength == pytest.approx(0.15)
    # subtle near rim -> exactly 0.08
    assert prompt_to_look_config("subtle rim light", base).rim_light_strength == pytest.approx(0.08)
    assert prompt_to_look_config("discreet rim light", base).rim_light_strength == pytest.approx(
        0.08
    )
    assert prompt_to_look_config(
        "luz de contorno muy discreta", base
    ).rim_light_strength == pytest.approx(0.08)
    assert prompt_to_look_config(
        "rim light molto discreta", base
    ).rim_light_strength == pytest.approx(0.08)
    # already-above-base rim is preserved by "mentioned" (max semantics)
    hi = LookConfig(rim_light_strength=0.30)
    assert prompt_to_look_config("rim light", hi).rim_light_strength == pytest.approx(0.30)


def test_shadow_variants_es_it():
    base = LookConfig(shadow_blur=12, shadow_opacity=0.25)
    soft = prompt_to_look_config("sombra suave", base)
    assert soft.shadow_blur == 18
    assert soft.shadow_opacity == pytest.approx(0.25)
    strong = prompt_to_look_config("ombra marcata", base)
    assert strong.shadow_opacity == pytest.approx(0.40)
    strong_en = prompt_to_look_config("strong shadow", base)
    assert strong_en.shadow_opacity == pytest.approx(0.40)


def test_spotlight_and_vignette_variants():
    base = LookConfig(spotlight_strength=0.05, vignette_strength=0.05)
    assert prompt_to_look_config("spotlight", base).spotlight_strength == pytest.approx(0.15)
    assert prompt_to_look_config("slight spotlight", base).spotlight_strength == pytest.approx(0.15)
    hi = LookConfig(spotlight_strength=0.40)
    assert prompt_to_look_config("spotlight", hi).spotlight_strength == pytest.approx(0.40)
    assert prompt_to_look_config("slight spotlight", hi).spotlight_strength == pytest.approx(0.15)

    assert prompt_to_look_config("vignette", base).vignette_strength == pytest.approx(0.15)
    assert prompt_to_look_config("slight vignette", base).vignette_strength == pytest.approx(0.10)
    assert prompt_to_look_config("vignette leve", base).vignette_strength == pytest.approx(0.10)


def test_fill_delicate_only_when_mentioned():
    base = LookConfig(fill_light_strength=0.30)
    assert prompt_to_look_config("delicate fill light", base).fill_light_strength == pytest.approx(
        0.24
    )
    assert prompt_to_look_config("fill delicada", base).fill_light_strength == pytest.approx(0.24)
    assert prompt_to_look_config("relleno suave", base).fill_light_strength == pytest.approx(0.24)
    # not mentioned -> unchanged
    assert prompt_to_look_config("warm light", base).fill_light_strength == pytest.approx(0.30)


def test_multiple_presets_last_strong_wins_with_warning():
    result, warnings = parse_prompt_with_warnings("natural look. cinematic look.", LookConfig())
    assert result.preset == "cinematic"
    assert any("preset" in w.lower() for w in warnings)

    result, warnings = parse_prompt_with_warnings("cinematic look. natural look.", LookConfig())
    assert result.preset == "natural"
    assert any("preset" in w.lower() for w in warnings)


def test_preset_word_starts_from_preset_not_base_then_adjustments_apply():
    base = LookConfig(dramatic_intensity=99, key_light_strength=0.9, color_temperature_kelvin=7000)
    result = prompt_to_look_config("cinematic look, intensity 30%", base)
    preset = load_preset("cinematic")
    assert result.preset == "cinematic"
    assert result.dramatic_intensity == 30
    assert result.key_light_strength == pytest.approx(preset.key_light_strength)
    assert result.color_temperature_kelvin == preset.color_temperature_kelvin


def test_unrecognised_clause_warns_but_recognised_clause_applies():
    result, warnings = parse_prompt_with_warnings(
        "cinematic look. teleport to the moon", LookConfig()
    )
    assert result.preset == "cinematic"
    assert any("teleport" in w for w in warnings)


def test_preservation_and_background_phrases_are_recognised_noops():
    base = LookConfig()
    for prompt in (
        "keep the face unchanged",
        "mantén el rostro original",
        "non modificare la persona",
        "do not change the performance",
        "sfondo: studio grigio",
        "background: grey studio",
    ):
        result, warnings = parse_prompt_with_warnings(prompt, base)
        assert result == base, prompt
        assert warnings == [], prompt


def test_result_always_validated():
    # extreme numbers must clamp, never raise ValidationError
    result = prompt_to_look_config("intensity 999%, warm warm warm warm", LookConfig())
    assert 0 <= result.dramatic_intensity <= 100
    assert 3200 <= result.color_temperature_kelvin <= 9000


# --- fix round 1: background warmth exclusion + spot light concept ---------


def test_warm_background_alone_is_noop():
    base = LookConfig()
    for prompt in (
        "background: warm grey studio",
        "sfondo: studio grigio caldo",
        "fondo gris muy cálido",
        "cool background: cold dark studio",
    ):
        result, warnings = parse_prompt_with_warnings(prompt, base)
        assert result == base, prompt
        assert result.color_temperature_kelvin == 5600, prompt
        assert warnings == [], prompt


def test_no_spot_light_two_word_negation():
    result, warnings = parse_prompt_with_warnings("no spot light", LookConfig())
    assert result.spotlight_strength == 0.0
    assert warnings == []


def test_bare_spot_light_two_word_concept():
    result, warnings = parse_prompt_with_warnings("spot light", LookConfig(spotlight_strength=0.05))
    assert result.spotlight_strength == pytest.approx(0.15)
    assert warnings == []


def test_spot_light_leggero_does_not_soften_key():
    result, warnings = parse_prompt_with_warnings(
        "spot light leggero", LookConfig(key_light_strength=0.55, spotlight_strength=0.4)
    )
    assert result.key_light_strength == pytest.approx(0.55)
    assert result.spotlight_strength == pytest.approx(0.15)
    assert warnings == []


def test_soft_rim_light_does_not_soften_key():
    result, warnings = parse_prompt_with_warnings(
        "soft rim light", LookConfig(key_light_strength=0.55, rim_light_strength=0.10)
    )
    assert result.key_light_strength == pytest.approx(0.55)
    # rim mentioned, no subtle word ("soft" is not one) -> max(current, 0.15)
    assert result.rim_light_strength == pytest.approx(0.15)
    assert warnings == []


def test_explicit_soft_key_light_still_softens_key():
    result = prompt_to_look_config(
        "soft key light from the left", LookConfig(key_light_strength=0.55)
    )
    assert result.key_light_strength == pytest.approx(0.55 * 0.8)
    assert result.light_direction == "left"


# --- build_look precedence ---------------------------------------------------


def test_build_look_explicit_preset_arg_overrides_prompt_preset_word():
    # Final-review precedence: explicit preset arg > prompt preset word >
    # base/settings.look > defaults.
    result = build_look(prompt="natural", preset="cinematic")
    assert result.preset == "cinematic"
    assert result.dramatic_intensity == load_preset("cinematic").dramatic_intensity


def test_build_look_preset_arg_only():
    result = build_look(preset="cinematic")
    assert result == load_preset("cinematic")


def test_build_look_neither_defaults():
    assert build_look() == LookConfig()
    assert build_look(prompt=None, preset=None, base=None) == LookConfig()


def test_build_look_base_arg_without_preset_word_applies_adjustments_to_base():
    base = LookConfig(color_temperature_kelvin=5900, preset="professional")
    result = build_look(prompt="warm light, intensity 20%", base=base)
    assert result.preset == "professional"
    assert result.color_temperature_kelvin == 5500
    assert result.dramatic_intensity == 20


def test_build_look_preset_arg_beats_base_arg():
    # base is used only when preset is None (run_job passes settings.look
    # as base only when no explicit preset was given).
    base = LookConfig(preset="natural")
    result = build_look(preset="cinematic", base=base)
    assert result.preset == "cinematic"


def test_build_look_prompt_preset_overrides_base_arg():
    base = LookConfig(preset="professional", dramatic_intensity=99)
    result = build_look(prompt="audition look", base=base)
    assert result.preset == "audition"
    assert result.dramatic_intensity == load_preset("audition").dramatic_intensity


def test_build_look_invalid_preset_arg_raises():
    with pytest.raises((FileNotFoundError, ValueError)):
        build_look(preset="no-such-preset")
