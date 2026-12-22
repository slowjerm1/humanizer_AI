"""Configuration and mode metadata service."""

from __future__ import annotations

from ai_engine.config import MODE_PROFILES, WritingConfig


def available_modes() -> list[dict]:
    return [
        {
            "id": mode.value,
            "name": mode.value.replace("_", " ").title(),
            "description": profile.description,
            "profile": {
                "ai_ism_rate": profile.ai_ism_rate,
                "lexical_rate": profile.lexical_rate,
                "contraction_rate": profile.contraction_rate,
                "sentence_split_rate": profile.sentence_split_rate,
                "transition_rate": profile.transition_rate,
                "paragraph_rate": profile.paragraph_rate,
                "shorten_rate": profile.shorten_rate,
                "expand_rate": profile.expand_rate,
                "spelling_rate": profile.spelling_rate,
            },
        }
        for mode, profile in MODE_PROFILES.items()
    ]


def config_schema() -> dict:
    return {
        "modes": available_modes(),
        "rewrite_levels": ["quality", "balanced", "max"],
        "writing_levels": [
            "default",
            "easy",
            "fairly_easy",
            "fairly_difficult",
            "very_difficult",
        ],
        "tones": [
            "free",
            "standard",
            "academic",
            "simple",
            "flowing",
            "informal",
            "formal",
            "expand",
            "shorten",
        ],
        "languages": ["british_english", "american_english"],
        "defaults": WritingConfig().to_dict(),
        "custom_instruction_keywords": [
            "no contractions",
            "short sentences",
            "simple / plain",
            "no spelling changes",
            "no transitions",
            "formal",
        ],
    }


def validate_config(data: dict) -> WritingConfig:
    return WritingConfig.from_dict(data)