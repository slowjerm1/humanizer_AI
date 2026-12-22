"""Modeled per-detector score projections.

The report can always state how *this* detector scored the text. It cannot call
eight third-party detectors on every run: most publish no API, all of them would
send the text off the machine, and several are paid. So this module *projects*
what a set of well-known detectors would likely report, from the same linguistic
signals the local detector already measures.

These are explicitly modelled estimates, not API results. Each detector is
described by the signal family it is known to weight (perplexity and burstiness,
phrasing and repetition, academic uniformity, lexical variety, formality), and
the projection is a transparent, deterministic transform of the document's own
AI-leaning signals. Every result carries ``approach="modeled_estimate"`` so the
UI can label it honestly and never present it as a measurement.
"""

from __future__ import annotations

from ai_engine.textutils import clamp

# Each detector names the signal family it is known to weight, and the relative
# weight it gives each AI-leaning signal (all signal values are 0..1 and rise
# with AI-likeness). The projections spread around the document's own score by
# how differently each family reacts to this particular text.
DETECTOR_PROFILES: tuple[dict[str, object], ...] = (
    {
        "id": "gptzero",
        "label": "GPTZero",
        "family": "perplexity + burstiness",
        "weights": {
            "trigram_repetition": 0.9,
            "sentence_length_variation": 0.7,
            "avg_sentence_length": 0.3,
            "very_short_sentences": 0.3,
        },
        "blurb": "Weights how predictable the wording is and how uniform the sentence lengths are.",
    },
    {
        "id": "originality",
        "label": "Originality.ai",
        "family": "phrasing + pattern density",
        "weights": {
            "ai_phrase_density": 1.0,
            "ai_starter_ratio": 0.6,
            "hedging_density": 0.4,
            "nominalization_ratio": 0.4,
        },
        "blurb": "Weights formulaic phrasing and repetition of template-like patterns.",
    },
    {
        "id": "turnitin",
        "label": "Turnitin",
        "family": "academic uniformity",
        "weights": {
            "avg_sentence_length": 0.6,
            "very_long_sentences": 0.5,
            "nominalization_ratio": 0.5,
            "sentence_length_variation": 0.5,
        },
        "blurb": "Weights academic uniformity: long, evenly built, nominalised sentences.",
    },
    {
        "id": "copyleaks",
        "label": "Copyleaks",
        "family": "lexical variety + repetition",
        "weights": {
            "trigram_repetition": 0.8,
            "mean_word_length": 0.6,
            "long_word_ratio": 0.5,
            "function_word_ratio": 0.4,
        },
        "blurb": "Weights lexical profile: long words, sparse function words, low repetition.",
    },
    {
        "id": "winston",
        "label": "Winston AI",
        "family": "burstiness + readability",
        "weights": {
            "sentence_length_variation": 0.8,
            "very_short_sentences": 0.5,
            "very_long_sentences": 0.4,
            "comma_per_sentence": 0.3,
        },
        "blurb": "Weights burstiness: how much sentence length and rhythm vary.",
    },
    {
        "id": "sapling",
        "label": "Sapling.ai",
        "family": "phrasing + punctuation",
        "weights": {
            "ai_phrase_density": 0.7,
            "comma_per_sentence": 0.6,
            "ai_starter_ratio": 0.5,
            "hedging_density": 0.4,
        },
        "blurb": "Weights phrasing and punctuation cadence.",
    },
    {
        "id": "zerogpt",
        "label": "ZeroGPT",
        "family": "repetition + length",
        "weights": {
            "trigram_repetition": 0.6,
            "very_long_sentences": 0.5,
            "avg_sentence_length": 0.5,
            "function_word_ratio": 0.3,
        },
        "blurb": "Weights long sentences and repeated token patterns.",
    },
    {
        "id": "writer",
        "label": "Writer.com",
        "family": "style + formality",
        "weights": {
            "contraction_ratio": 0.9,
            "first_person_ratio": 0.7,
            "second_person_ratio": 0.4,
            "nominalization_ratio": 0.4,
        },
        "blurb": "Weights voice and formality: contractions and personal pronouns.",
    },
)

# Maximum points a detector may deviate from the document score.
_GAIN = 22.0


def _signal_map(signals) -> dict[str, float]:
    return {signal.key: float(signal.value) for signal in signals}


def _projection_offset(weights: dict[str, float], values: dict[str, float]) -> float:
    total = sum(weights.values()) or 1.0
    # Each signal's distance from the neutral 0.5 boundary, weighted.
    return sum(weight * (values.get(key, 0.0) - 0.5) for key, weight in weights.items()) / total


def _drivers(weights: dict[str, float], values: dict[str, float], limit: int = 2) -> list[dict[str, float]]:
    scored = sorted(
        weights.items(),
        key=lambda item: item[1] * (values.get(item[0], 0.0) - 0.5),
        reverse=True,
    )
    return [
        {"signal": key, "value": round(values.get(key, 0.0), 3)}
        for key, _weight in scored[:limit]
        if values.get(key, 0.0) >= 0.5
    ]


def project_detector_scores(signals, base_score: float, margin: float = 20.0) -> dict:
    """Project what eight well-known detectors would likely report.

    ``signals`` is the list of :class:`~detection_engine.heuristics.Signal`
    produced by the local detector; ``base_score`` is the document's own score;
    ``margin`` is the uncertainty margin used to size each projection band.
    """
    values = _signal_map(signals)
    band = round(min(28.0, max(7.0, margin * 0.6 + 6.0)), 1)
    detectors: list[dict[str, object]] = []
    for profile in DETECTOR_PROFILES:
        weights = profile["weights"]  # type: ignore[assignment]
        offset = _projection_offset(weights, values)  # type: ignore[arg-type]
        projected = clamp(base_score + offset * 2.0 * _GAIN, 0.0, 100.0)
        drivers = _drivers(weights, values)  # type: ignore[arg-type]
        if drivers:
            rationale = f"{profile['blurb']} Strongest on: {', '.join(item['signal'].replace('_', ' ') for item in drivers)}."
        else:
            rationale = f"{profile['blurb']} No dominant signal in this text."
        detectors.append(
            {
                "id": profile["id"],
                "label": profile["label"],
                "family": profile["family"],
                "projected": round(projected, 1),
                "low": round(clamp(projected - band, 0.0, 100.0), 1),
                "high": round(clamp(projected + band, 0.0, 100.0), 1),
                "delta": round(projected - base_score, 1),
                "drivers": drivers,
                "rationale": rationale,
            }
        )
    detectors.sort(key=lambda item: item["projected"], reverse=True)
    spread = [item["projected"] for item in detectors]
    return {
        "approach": "modeled_estimate",
        "base_score": round(base_score, 1),
        "band": band,
        "range": {
            "low": round(min(spread), 1) if spread else 0.0,
            "high": round(max(spread), 1) if spread else 0.0,
        },
        "detectors": detectors,
        "note": (
            "These are modelled projections from this text's own measured signals, "
            "not API results from the named services. Each detector is modelled by the "
            "signal family it is known to weight, so the spread shows how differently "
            "those families would react - it is not a claim about what any service "
            "would actually return. Only the local HAI-DX score above is measured here."
        ),
    }
