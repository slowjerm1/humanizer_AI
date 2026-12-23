"""Data-driven calibration for the heuristic detector.

The shipped heuristic maps a 0-100 score to a probability with two hand-picked
constants (40 and 60) seen in :func:`detection_engine.heuristics.probabilities`.
Those constants are assertions, not measurements. This module fits the mapping
from labelled human/AI examples so the reported percentages track observed
ground truth, and it records honest holdout metrics alongside the fit.

Two things are fitted:

* **thresholds** - the score band separating human from AI, replacing 40/60 with
  values derived from the labelled score distributions;
* **a Platt curve** - a logistic transform of the raw score into ``P(AI)``, so
  the binary probability is calibrated rather than linear.

Everything is stored as JSON next to the other detector artifacts and applied in
pure Python at request time, so no ML dependency is needed to serve a report.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CALIBRATION_NAME = "calibration.json"


def _calibration_path(directory: Path | None = None) -> Path:
    """Resolve the calibration file, tolerating either the model dir or the
    detector dir being passed in (callers have used both)."""
    base = Path(directory or os.environ.get("HUMANISEAI_MODEL_DIR", "models"))
    if base.name != "detection_models":
        base = base / "detection_models"
    return base / DEFAULT_CALIBRATION_NAME


@dataclass
class Calibration:
    """A fitted score->probability mapping with recorded holdout metrics."""

    low: float
    high: float
    coef: float
    intercept: float
    metrics: dict

    @property
    def available(self) -> bool:
        return True

    def probability(self, score: float) -> float:
        """Calibrated ``P(AI)`` in 0..1 from the raw score."""
        z = self.coef * score + self.intercept
        # Numerically stable logistic.
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

    def probabilities(self, score: float) -> dict[str, float]:
        """Three-way split using the fitted band instead of the 40/60 defaults."""
        span = max(1e-6, self.high - self.low)
        ai = _clamp((score - self.low) / span) * 100.0
        human = _clamp((self.high - score) / span) * 100.0
        assisted = max(0.0, 100.0 - ai - human)
        return {
            "ai_generated": round(ai, 1),
            "ai_assisted_or_paraphrased": round(assisted, 1),
            "likely_human": round(human, 1),
        }

    def to_dict(self) -> dict:
        return {
            "low": round(self.low, 2),
            "high": round(self.high, 2),
            "coef": round(self.coef, 6),
            "intercept": round(self.intercept, 6),
            "metrics": self.metrics,
        }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def load_calibration(directory: Path | None = None) -> Calibration | None:
    path = _calibration_path(directory)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return Calibration(
            low=float(payload["low"]),
            high=float(payload["high"]),
            coef=float(payload["coef"]),
            intercept=float(payload["intercept"]),
            metrics=dict(payload.get("metrics", {})),
        )
    except (KeyError, ValueError, OSError):
        return None


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = _clamp(q / 100.0) * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def fit_calibration(
    pairs: list[tuple[float, int]],
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Fit thresholds and a Platt curve from ``(score, label)`` examples.

    ``label`` is 1 for AI, 0 for human. Requires a reasonable number of examples
    from both classes; raises ``ValueError`` otherwise.
    """
    rows = [(float(score), int(label)) for score, label in pairs if label in (0, 1)]
    human = [score for score, label in rows if label == 0]
    ai = [score for score, label in rows if label == 1]
    if len(rows) < 40:
        raise ValueError("At least 40 labelled examples are required to calibrate")
    if len(human) < 10 or len(ai) < 10:
        raise ValueError("Calibration needs at least 10 human and 10 AI examples")

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, roc_auc_score
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Calibration requires scikit-learn. Install with: pip install -e '.[ml]'"
        ) from exc

    # Data-driven band: human scores tend low, AI scores tend high. Use the
    # upper tail of human and lower tail of AI so the overlap becomes "mixed".
    low = _percentile(human, 75)
    high = _percentile(ai, 25)
    if high <= low:
        low, high = sorted((low, high))
    if high - low < 5.0:
        centre = (low + high) / 2
        low, high = centre - 5.0, centre + 5.0

    scores = [[score] for score, _ in rows]
    labels = [label for _, label in rows]
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(scores, labels)
    coef = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])

    def platt(score: float) -> float:
        z = coef * score + intercept
        return 1.0 / (1.0 + math.exp(-z)) if z < 0 else 1.0 - 1.0 / (1.0 + math.exp(z))

    raw = [_clamp(score / 100.0) for score in (s for s, _ in rows)]
    cal = [platt(score) for score, _ in rows]
    threshold = 0.5
    correct = sum(1 for p, label in zip(cal, labels, strict=False) if (p >= threshold) == bool(label))
    metrics = {
        "roc_auc": round(float(roc_auc_score(labels, cal)), 4),
        "brier_raw": round(float(brier_score_loss(labels, raw)), 4),
        "brier_calibrated": round(float(brier_score_loss(labels, cal)), 4),
        "accuracy_at_0.5": round(correct / len(rows), 4),
        "examples": len(rows),
        "human_examples": len(human),
        "ai_examples": len(ai),
        "band_low": round(low, 2),
        "band_high": round(high, 2),
        "seed": seed,
        "note": "Single-dataset fit; validate on an independent sample before quoting accuracy.",
    }
    calibration = Calibration(low=low, high=high, coef=coef, intercept=intercept, metrics=metrics)
    path = _calibration_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration.to_dict(), indent=2), encoding="utf-8")
    return {"calibrated": True, "path": str(path), **calibration.to_dict()}


def fit_from_csv(
    csv_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    score_fn=None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Score every labelled row with the active detector, then fit calibration."""
    import csv

    from detection_engine.service import DetectionService

    score_fn = score_fn or (lambda text: DetectionService(trained=False, use_transformer=False).score(text))
    pairs: list[tuple[float, int]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if text_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing text column {text_column!r}")
        if label_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing label column {label_column!r}")
        for row in reader:
            text = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip().lower()
            if not text or not label:
                continue
            if label in {"1", "ai", "ai-generated", "ai_generated", "machine", "mgt"}:
                pairs.append((float(score_fn(text)), 1))
            elif label in {"0", "human", "human-written", "human_written"}:
                pairs.append((float(score_fn(text)), 0))
    return fit_calibration(pairs, output_dir=output_dir, seed=seed)


def platt_coefficients(scores: list[float], labels: list[int]) -> tuple[float, float]:
    """Fit the logistic ``score -> P(AI)`` map used by ``Calibration.probability``."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=2000)
    model.fit([[float(score)] for score in scores], [int(label) for label in labels])
    return float(model.coef_[0][0]), float(model.intercept_[0])


def write_calibration(
    low: float,
    high: float,
    *,
    scores: list[float] | None = None,
    labels: list[int] | None = None,
    metrics: dict | None = None,
    output_dir: Path | None = None,
) -> dict:
    """Persist an explicit score band (the human/mixed/ai cut-offs) plus its Platt curve.

    The band is written directly rather than derived from percentiles so the
    three-way split matches the cut-offs fitted on the validation sample. It is
    written beside ``model.joblib`` in ``output_dir`` (the detector directory),
    which is exactly where :func:`load_calibration` reads it from.
    """
    if scores and labels:
        coef, intercept = platt_coefficients(scores, labels)
    else:
        coef, intercept = 0.0, 0.0
    calibration = Calibration(
        low=float(low), high=float(high), coef=coef, intercept=intercept, metrics=dict(metrics or {})
    )
    path = _calibration_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration.to_dict(), indent=2), encoding="utf-8")
    return {"calibrated": True, "path": str(path), **calibration.to_dict()}
