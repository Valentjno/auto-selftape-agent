"""Validated lighting configuration (pinned interface).

``LookConfig`` is the single validated representation of a look. Natural
language prompts (Task 7) are parsed into this model only — no prompt text
is ever passed to a generative model.
"""

from typing import Literal

from pydantic import BaseModel, Field

LightDirection = Literal["left", "right", "frontal", "high"]


class LookConfig(BaseModel):
    """Procedural lighting parameters, all range-validated."""

    preset: str = "professional"
    dramatic_intensity: int = Field(default=35, ge=0, le=100)
    key_light_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    fill_light_strength: float = Field(default=0.30, ge=0.0, le=1.0)
    rim_light_strength: float = Field(default=0.10, ge=0.0, le=1.0)
    shadow_opacity: float = Field(default=0.25, ge=0.0, le=1.0)
    shadow_blur: int = Field(default=12, ge=0, le=100)  # px, 0..100
    spotlight_strength: float = Field(default=0.15, ge=0.0, le=1.0)
    vignette_strength: float = Field(default=0.10, ge=0.0, le=1.0)
    # Kelvin range matches the prompt parser's clamp (3200..9000).
    color_temperature_kelvin: int = Field(default=5600, ge=3200, le=9000)
    light_direction: LightDirection = "left"
    background_blur: float = Field(default=0.0, ge=0.0, le=1.0)
    subject_color_match: float = Field(default=0.0, ge=0.0, le=1.0)
