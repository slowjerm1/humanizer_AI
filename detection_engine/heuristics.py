"""Calibrated heuristic AI-likeness scoring.

The reference points below come from the linguistic signals documented in
the HumaniseAI detector report supplied with this project (AI vs human
averages for sentence length, function-word ratio, word length and 3-gram
repetition). They are used as *documented calibration references*, not as a
claim of validated accuracy. A trained classifier can replace this scorer
when a labelled dataset is supplied; see ``classifier.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ai_engine.textutils import clamp
from detection_engine.features import FeatureSet, sentence_feature_dict

HUMAN_REFERENCES = {
    "avg_sentence_length": 23.2,
    "function_word_ratio": 0.402,
    "mean_word_length": 5.24,
    "trigram_repetition": 0.035,
}
AI_REFERENCES = {
    "avg_sentence_length": 29.2,
    "function_word_ratio": 0.33,
    "mean_word_length": 5.86,
    "trigram_repetition": 0.014,
}


@dataclass
class Signal:
    key: str
    label: str
    value: float
    weight: float
    detail: str

    @property
    def contribution(self) -> float:
        return self.value * self.weight


def _signals(features: FeatureSet) -> list[Signal]:
    f = features
    return [
        Signal(
            "avg_sentence_length",
            "Average sentence length",
            clamp((f.avg_sentence_length - 23.2) / 6.0),
            1.2,
            f"Average sentence length is {f.avg_sentence_length:.1f} words "
            f"(human reference {HUMAN_REFERENCES['avg_sentence_length']}, "
            f"AI reference {AI_REFERENCES['avg_sentence_length']}).",
        ),
        Signal(
            "very_long_sentences",
            "Very long sentences (41+ words)",
            clamp(f.very_long_sentence_ratio / 0.15),
            0.8,
            f"{f.very_long_sentence_ratio:.0%} of sentences contain 41 or more words.",
        ),
        Signal(
            "very_short_sentences",
            "Very short sentences (3-8 words)",
            clamp((0.12 - f.very_short_sentence_ratio) / 0.12),
            0.7,
            f"Only {f.very_short_sentence_ratio:.0%} of sentences are 3-8 words long; "
            "human prose usually varies sentence length more.",
        ),
        Signal(
            "sentence_length_variation",
            "Sentence-length variation",
            clamp((8.0 - f.sentence_length_std) / 8.0),
            0.5,
            f"Sentence-length standard deviation is {f.sentence_length_std:.1f} words.",
        ),
        Signal(
            "function_word_ratio",
            "Function-word ratio",
            clamp((0.402 - f.function_word_ratio) / 0.072),
            1.0,
            f"Function-word ratio is {f.function_word_ratio:.3f} "
            f"(human reference {HUMAN_REFERENCES['function_word_ratio']}, "
            f"AI reference {AI_REFERENCES['function_word_ratio']}).",
        ),
        Signal(
            "mean_word_length",
            "Mean word length",
            clamp((f.mean_word_length - 5.24) / 0.62),
            0.8,
            f"Mean word length is {f.mean_word_length:.2f} characters "
            f"(human reference {HUMAN_REFERENCES['mean_word_length']}, "
            f"AI reference {AI_REFERENCES['mean_word_length']}).",
        ),
        Signal(
            "long_word_ratio",
            "Long-word ratio",
            clamp((f.long_word_ratio - 0.16) / 0.16),
            0.6,
            f"{f.long_word_ratio:.0%} of words contain seven or more characters.",
        ),
        Signal(
            "trigram_repetition",
            "Self-repetition (3-grams)",
            clamp((0.035 - f.trigram_repetition) / 0.035),
            0.9,
            f"3-gram repetition is {f.trigram_repetition:.1%} "
            f"(human reference {HUMAN_REFERENCES['trigram_repetition']:.1%}, "
            f"AI reference {AI_REFERENCES['trigram_repetition']:.1%}).",
        ),
        Signal(
            "ai_phrase_density",
            "Formulaic AI phrasing",
            clamp(f.ai_phrase_density / 2.0),
            1.2,
            f"Detected {f.ai_phrase_count} formulaic AI-style phrases "
            f"({f.ai_phrase_density:.2f} per 100 words).",
        ),
        Signal(
            "hedging_density",
            "Hedging and qualification",
            clamp(f.hedging_density / 2.5),
            0.5,
            f"Hedging density is {f.hedging_density:.2f} per 100 words.",
        ),
        Signal(
            "ai_starter_ratio",
            "AI-typical sentence starters",
            clamp((f.ai_starter_ratio - 0.10) / 0.35),
            0.7,
            f"{f.ai_starter_ratio:.0%} of sentences begin with AI-typical framing.",
        ),
        Signal(
            "nominalization_ratio",
            "Nominalisation",
            clamp((f.nominalization_ratio - 0.04) / 0.08),
            0.5,
            f"Nominalisation ratio is {f.nominalization_ratio:.3f}.",
        ),
        Signal(
            "passive_ratio",
            "Passive constructions",
            clamp(f.passive_ratio / 1.5),
            0.3,
            f"Passive constructions per sentence: {f.passive_ratio:.2f}.",
        ),
        Signal(
            "contraction_ratio",
            "Contractions (human marker)",
            clamp(1.0 - f.contraction_ratio / 0.02),
            0.5,
            f"Contraction ratio is {f.contraction_ratio:.3f}; contractions are more "
            "typical of informal human writing.",
        ),
        Signal(
            "first_person_ratio",
            "First-person voice (human marker)",
            clamp(1.0 - f.first_person_ratio / 0.015),
            0.4,
            f"First-person pronoun ratio is {f.first_person_ratio:.3f}.",
        ),
        Signal(
            "second_person_ratio",
            "Second-person voice (human marker)",
            clamp(1.0 - f.second_person_ratio / 0.015),
            0.3,
            f"Second-person pronoun ratio is {f.second_person_ratio:.3f}.",
        ),
        Signal(
            "question_ratio",
            "Questions (human marker)",
            clamp(1.0 - f.question_ratio / 0.08),
            0.3,
            f"{f.question_ratio:.0%} of sentences are questions.",
        ),
        Signal(
            "comma_per_sentence",
            "Comma density",
            clamp((f.comma_per_sentence - 2.0) / 3.0),
            0.3,
            f"Average commas per sentence: {f.comma_per_sentence:.1f}.",
        ),
    ]


def score_features(features: FeatureSet) -> tuple[float, list[Signal]]:
    signals = _signals(features)
    total_weight = sum(signal.weight for signal in signals)
    score = 100.0 * sum(signal.contribution for signal in signals) / total_weight
    return clamp(score, 0.0, 100.0), signals


def probabilities(score: float) -> dict[str, float]:
    ai = clamp((score - 40.0) / 60.0) * 100.0
    human = clamp((60.0 - score) / 60.0) * 100.0
    assisted = max(0.0, 100.0 - ai - human)
    return {
        "ai_generated": round(ai, 1),
        "ai_assisted_or_paraphrased": round(assisted, 1),
        "likely_human": round(human, 1),
    }


def category(score: float) -> str:
    if score >= 70:
        return "Very likely AI-generated"
    if score >= 45:
        return "AI-assisted / paraphrased"
    return "Likely human"


def uncertainty(
    features: FeatureSet, signals: list[Signal], score: float | None = None
) -> dict[str, object]:
    """Estimate a confidence band from length and signal agreement."""
    values = [signal.value for signal in signals]
    mean = sum(values) / len(values)
    centre = mean * 100 if score is None else score
    disagreement = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
    length_margin = max(5.0, 35.0 - features.word_count / 30.0)
    margin = min(45.0, length_margin + disagreement * 30.0)
    if features.word_count >= 500 and disagreement < 0.25:
        confidence = "high"
    elif features.word_count >= 150:
        confidence = "medium"
    else:
        confidence = "low"
    return {
        "confidence": confidence,
        "margin": round(margin, 1),
        "lower_bound": round(max(0.0, centre - margin), 1),
        "upper_bound": round(min(100.0, centre + margin), 1),
        "signal_disagreement": round(disagreement, 3),
        "note": (
            "This is a probabilistic estimate of linguistic characteristics, not "
            "proof of authorship. Short or highly edited texts are less reliable."
        ),
    }


# Named sentence-level drivers. Each entry is (key, label, value_fn, weight).
# ``value_fn`` maps the compact sentence features to a 0..1 AI-leaning value.
_SENTENCE_DRIVERS = (
    ("formulaic_phrase", "Formulaic AI phrasing", lambda f: clamp(f["ai_phrase_hits"] / 1.0), 1.5),
    ("long_sentence", "Long sentence (20+ words)", lambda f: clamp((f["word_count"] - 20) / 15), 0.8),
    ("long_words", "High proportion of long words", lambda f: clamp((f["long_word_ratio"] - 0.15) / 0.25), 0.7),
    ("ai_starter", "AI-typical sentence opening", lambda f: f["starts_with_ai"], 0.6),
    ("low_function_words", "Low function-word ratio", lambda f: clamp((0.40 - f["function_word_ratio"]) / 0.10), 0.6),
    ("nominalisation", "Nominalisation", lambda f: clamp((f["nominalization_ratio"] - 0.05) / 0.15), 0.5),
    ("hedging", "Hedging and qualification", lambda f: clamp(f["hedging_density"] / 3.0), 0.4),
)


def sentence_drivers(sentence: str) -> list[dict[str, object]]:
    """Named AI-leaning signals behind a single sentence, strongest first.

    This is what lets a flag *name its signal* rather than only quoting the
    sentence: only drivers above the 0.5 boundary are reported.
    """
    features = sentence_feature_dict(sentence)
    drivers = [
        {"key": key, "label": label, "value": round(value_fn(features), 3)}
        for key, label, value_fn, _weight in _SENTENCE_DRIVERS
        if value_fn(features) >= 0.5
    ]
    drivers.sort(key=lambda item: item["value"], reverse=True)
    return drivers


def score_sentence(sentence: str) -> dict[str, object]:
    features = sentence_feature_dict(sentence)
    word_count = features["word_count"]
    if word_count < 3:
        return {"score": 15.0, "label": "human", "signals": [], **features}
    signals = [
        (clamp((word_count - 20) / 15), 0.8),
        (clamp((features["long_word_ratio"] - 0.15) / 0.25), 0.7),
        (clamp((0.40 - features["function_word_ratio"]) / 0.10), 0.6),
        (clamp(features["ai_phrase_hits"] / 1.0), 1.5),
        (clamp(features["hedging_density"] / 3.0), 0.4),
        (clamp((features["nominalization_ratio"] - 0.05) / 0.15), 0.5),
        (features["starts_with_ai"], 0.6),
        (1.0 - features["is_question"], 0.2),
        (1.0 - features["has_citation"], 0.1),
    ]
    total_weight = sum(weight for _, weight in signals)
    score = 100.0 * sum(value * weight for value, weight in signals) / total_weight
    score = clamp(score, 0.0, 100.0)
    label = "ai" if score >= 65 else "mixed" if score >= 40 else "human"
    return {
        "score": round(score, 1),
        "label": label,
        "signals": sentence_drivers(sentence),
        **features,
    }


# Documented reference points for the four signals with published AI/human
# averages (the same constants the scorer is anchored on). Used by the
# "challenge this flag" comparison so a user can see *their* figure next to the
# typical human and AI values - no ranges are invented beyond these references.
SIGNAL_REFERENCE: dict[str, dict[str, object]] = {
    "avg_sentence_length": {
        "feature": "avg_sentence_length",
        "unit": "words",
        "decimals": 1,
        "human": HUMAN_REFERENCES["avg_sentence_length"],
        "ai": AI_REFERENCES["avg_sentence_length"],
    },
    "function_word_ratio": {
        "feature": "function_word_ratio",
        "unit": "ratio",
        "decimals": 3,
        "human": HUMAN_REFERENCES["function_word_ratio"],
        "ai": AI_REFERENCES["function_word_ratio"],
    },
    "mean_word_length": {
        "feature": "mean_word_length",
        "unit": "characters",
        "decimals": 2,
        "human": HUMAN_REFERENCES["mean_word_length"],
        "ai": AI_REFERENCES["mean_word_length"],
    },
    "trigram_repetition": {
        "feature": "trigram_repetition",
        "unit": "repetition rate",
        "decimals": 3,
        "human": HUMAN_REFERENCES["trigram_repetition"],
        "ai": AI_REFERENCES["trigram_repetition"],
    },
}


def challenge_points(
    features: FeatureSet, signals: list[Signal], limit: int = 6
) -> list[dict[str, object]]:
    """Per-signal comparison of *this* text against typical human/AI figures.

    For the four signals with published references it names the figure, the
    human reference and the AI reference and says which side the text falls on.
    For the remaining signals it reports the observed value and the engine's
    reason, and states plainly that no published mean is available - it never
    fabricates a reference range.
    """
    ranked = sorted(signals, key=lambda signal: signal.contribution, reverse=True)
    points: list[dict[str, object]] = []
    for signal in ranked[:limit]:
        reference = SIGNAL_REFERENCE.get(signal.key)
        entry: dict[str, object] = {
            "signal": signal.key,
            "label": signal.label,
            "value": round(signal.value, 3),
            "direction": "ai" if signal.value >= 0.55 else "human" if signal.value <= 0.35 else "borderline",
            "detail": signal.detail,
            "reference": None,
            "note": signal.detail,
        }
        if reference:
            observed = getattr(features, str(reference["feature"]))
            decimals = int(reference["decimals"])
            human = float(reference["human"])
            ai = float(reference["ai"])
            # Which reference the observed value sits nearer to.
            nearer = "ai" if abs(observed - ai) <= abs(observed - human) else "human"
            entry["reference"] = {
                "observed": round(float(observed), decimals),
                "human": human,
                "ai": ai,
                "unit": reference["unit"],
                "nearer": nearer,
            }
            entry["note"] = (
                f"Your {signal.label.lower()} is {observed:.{decimals}f} {reference['unit']}. "
                f"Human writing averages {human:.{decimals}f} and AI writing about "
                f"{ai:.{decimals}f}; your figure sits closer to the "
                f"{'AI' if nearer == 'ai' else 'human'} reference."
            )
        points.append(entry)
    return points


def explanation_bullets(features: FeatureSet, signals: list[Signal], sentences: list[str]) -> list[dict]:
    """Create human-readable explanations with supporting sentence examples."""
    ranked = sorted(signals, key=lambda signal: signal.contribution, reverse=True)
    bullets: list[dict] = []
    for signal in ranked[:6]:
        example = _example_for(signal.key, sentences)
        if signal.value >= 0.55:
            text = signal.detail + " This pattern is more characteristic of AI-generated text."
        elif signal.value <= 0.35:
            text = signal.detail + " This pattern is more characteristic of human writing."
        else:
            text = signal.detail + " This signal is mixed or close to the reference boundary."
        bullets.append(
            {
                "signal": signal.key,
                "label": signal.label,
                "value": round(signal.value, 3),
                "text": text,
                "example": example,
            }
        )
    return bullets


def _example_for(key: str, sentences: list[str]) -> str:
    if not sentences:
        return ""
    if key in {"avg_sentence_length", "very_long_sentences"}:
        return max(sentences, key=lambda sentence: len(sentence.split()))
    if key in {"very_short_sentences", "sentence_length_variation"}:
        return min(sentences, key=lambda sentence: len(sentence.split()))
    if key == "ai_phrase_density":
        from detection_engine.features import ai_phrase_hits

        return max(sentences, key=ai_phrase_hits)
    if key == "ai_starter_ratio":
        from detection_engine.features import AI_STARTERS

        for sentence in sentences:
            if sentence.lower().lstrip().startswith(AI_STARTERS):
                return sentence
        return sentences[0]
    if key == "mean_word_length":
        def average_word_length(sentence: str) -> float:
            parts = sentence.split()
            return sum(len(word) for word in parts) / max(1, len(parts))

        return max(sentences, key=average_word_length)
    if key == "trigram_repetition":
        def word_count(sentence: str) -> int:
            return len(sentence.split())

        return max(sentences, key=word_count)
    return sentences[0]


# Stylistic cues that appear *more often* in some assistant-generated prose.
# They are weak, overlapping and also occur in human writing, so they are only
# ever reported as labelled impressions - never as a model identification.
_STOCK_PHRASES = (
    "delve", "tapestry", "realm", "landscape", "crucial", "vital", "pivotal",
    "moreover", "furthermore", "in conclusion", "it is important to note",
    "it is worth noting", "plays a significant role", "plays a crucial role",
    "in today's", "a testament to", "unlock the", "navigate the",
)
_EM_DASH_RE = re.compile(r"[—–]")
_CONTRAST_RE = re.compile(r"not (?:only|just|merely)\b")

ATTRIBUTION_NOTE = (
    "Weak, cue-based impression only. The specific AI model, product or version "
    "that produced this text cannot be determined from stylometry, and these cues "
    "also occur in human writing. Do not treat this as an identification."
)


def attribution(text: str, features: FeatureSet, score: float) -> dict[str, object]:
    """A deliberately weak stylometric fingerprint for assistant-style prose.

    Returns stylistic cues plus a coarse *family* impression. It never names a
    model: at best it says the text is *consistent with* a class of assistant
    writing, and only at low confidence.
    """
    f = features
    lowered = text.lower()
    cues: list[str] = []

    if score < 45:
        return {
            "confidence": "none",
            "family": "indeterminate",
            "cue_count": 0,
            "cues": [],
            "summary": "No consistent assistant-style fingerprint was detected.",
            "note": ATTRIBUTION_NOTE,
        }

    em_dashes = len(_EM_DASH_RE.findall(text))
    em_dash_per_100 = (em_dashes * 100 / f.word_count) if f.word_count else 0.0
    stock_hits = sum(1 for phrase in _STOCK_PHRASES if phrase in lowered)
    contrasts = len(_CONTRAST_RE.findall(lowered))

    if f.contraction_ratio < 0.004 and f.word_count >= 80:
        cues.append("Almost no contractions")
    if f.first_person_ratio < 0.004 and f.word_count >= 80:
        cues.append("Almost no first-person voice")
    if f.sentence_length_std < 6.0 and f.sentence_count >= 6:
        cues.append("Unusually uniform sentence lengths (low burstiness)")
    if f.very_long_sentence_ratio >= 0.25:
        cues.append("High proportion of very long sentences")
    if f.hedging_density >= 2.5:
        cues.append("Heavy hedging and qualification")
    if f.ai_starter_ratio >= 0.20:
        cues.append("Many sentences open with formulaic framing")
    if f.nominalization_ratio >= 0.10:
        cues.append("Heavy nominalisation")
    if stock_hits >= 2:
        cues.append("Stock assistant phrasing (for example 'crucial', 'moreover', 'delve')")
    if em_dash_per_100 >= 0.8:
        cues.append("Frequent em-dash asides")
    if contrasts >= 1:
        cues.append("Contrastive 'not only ... but also' constructions")
    if f.trigram_repetition <= 0.010 and f.word_count >= 150:
        cues.append("Very little lexical repetition")

    chatty = em_dash_per_100 >= 0.8 or contrasts >= 1
    formulaic = f.ai_phrase_density >= 0.6 or f.hedging_density >= 2.0 or f.nominalization_ratio >= 0.10
    if not cues:
        family = "indeterminate"
    elif chatty and formulaic:
        family = (
            "consistent with a general-purpose chat assistant "
            "(GPT-, Claude- or Gemini-style instruction-tuned models)"
        )
    elif chatty:
        family = "consistent with an instruction-tuned assistant writing conversationally"
    elif formulaic:
        family = (
            "consistent with formulaic academic/technical generation "
            "(assistant or older completion-style model)"
        )
    else:
        family = "indeterminate"

    if len(cues) >= 3 and f.word_count >= 150:
        confidence = "low"
    elif len(cues) >= 2:
        confidence = "very low"
    else:
        confidence = "none"
        family = "indeterminate"

    if not cues:
        summary = "Insufficient stylistic cues to suggest an assistant-style fingerprint."
    else:
        summary = (
            f"{len(cues)} weak assistant-style cue(s) found; these do not identify a model."
        )

    return {
        "confidence": confidence,
        "family": family,
        "cue_count": len(cues),
        "cues": cues,
        "summary": summary,
        "note": ATTRIBUTION_NOTE,
    }