"""Validated lighting configuration (pinned interface).

``LookConfig`` is the single validated representation of a look. Natural
language prompts (Task 7) are parsed into this model only — no prompt text
is ever passed to a generative model.
"""

from typing import Literal

from pydantic import BaseModel, Field

LightDirection = Literal["left", "right", "frontal", "high"]


class LookConfig(BaseModel):
    """Procedural lighting parameters, all range-validated.

    Field descriptions double as the human/agent reference: every knob that
    ``settings set``, the ``light`` command, presets, and prompts can change
    is described where it is defined. Change a look by changing values here
    (via settings), never by editing pipeline code.
    """

    preset: str = Field(
        default="professional",
        description="Base preset name (natural/professional/cinematic/dramatic/audition).",
    )
    dramatic_intensity: int = Field(
        default=35,
        ge=0,
        le=100,
        description="Drama 0-100; scales key/shadow/spotlight/vignette by 0.5 + intensity/100.",
    )
    key_light_strength: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Main directional light strength 0-1 (multiplicative, alpha-weighted).",
    )
    fill_light_strength: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Soft frontal fill lift 0-1, alpha-weighted.",
    )
    rim_light_strength: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Warm rim light on the subject edge band 0-1.",
    )
    shadow_opacity: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Cast-shadow darkness on the background 0-1 (0 = no shadow).",
    )
    shadow_blur: int = Field(
        default=12,
        ge=0,
        le=100,
        description="Shadow softness in px (Gaussian sigma = value/2; 0 = hard shadow).",
    )
    spotlight_strength: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Centre spotlight brightening of the background 0-1.",
    )
    vignette_strength: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Corner darkening of the background 0-1.",
    )
    # Kelvin range matches the prompt parser's clamp (3200..9000).
    color_temperature_kelvin: int = Field(
        default=5600,
        ge=3200,
        le=9000,
        description="Colour temperature Kelvin; 5600 neutral, lower warmer, higher cooler.",
    )
    light_direction: LightDirection = Field(
        default="left",
        description="Key-light side: left/right/frontal(centre)/high; drives key, rim, shadow.",
    )
    background_blur: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Background blur 0-1 (0 = sharp).",
    )
    subject_color_match: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Shift subject colours toward background ambient tone 0-1 (capped).",
    )
    edge_background_blend: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Blend soft edge pixels toward the chosen background 0-1.",
    )
