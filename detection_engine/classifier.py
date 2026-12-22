"""Optional trained detection classifier.

The platform ships with an interpretable heuristic scorer so it works with no
training data and makes no unverified accuracy claims. When a labelled CSV is
supplied, this module trains a scikit-learn logistic-regression classifier over
two feature families - the interpretable style features and a bag of the most
common words and word pairs - and records honest holdout metrics.

The model is three-way (``human`` / ``mixed`` / ``ai``) when the data carries a
"mixed" class (AI-assisted or AI-edited output) and binary otherwise. The
0-100 score it exposes is a monotone AI-likeness: full weight for ``ai``, half
weight for ``mixed``. No transformer or third-party LLM is required.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_DIR = Path(os.environ.get("HUMANISEAI_MODEL_DIR", "models")) / "detection_models"

# Canonical class names. ``mixed`` is AI-assisted / AI-edited output.
HUMAN = "human"
MIXED = "mixed"
AI = "ai"
DEFAULT_CUTOFFS = {"mixed": 45.0, "ai": 65.0}

_AI_LABELS = {"1", "ai", "ai-generated", "ai_generated", "machine", "machine-generated", "mgt", "generated"}
_MIXED_LABELS = {
    "2", "mixed", "assisted", "ai-assisted", "ai_assisted", "edited",
    "ai-edited", "ai_edited", "paraphrased", "revised",
}
_HUMAN_LABELS = {"0", "human", "human-written", "human_written", "real"}


@dataclass
class TrainedDetector:
    vectorizer: object
    model: object
    metadata: dict

    def class_probabilities(self, text: str) -> dict[str, float]:
        """Probability of each class, keyed by name (human / mixed / ai)."""
        matrix = self.vectorizer.transform([text])
        probabilities = self.model.predict_proba(matrix)[0]
        return {
            str(name): float(probability)
            for name, probability in zip(self.model.classes_, probabilities, strict=False)
        }

    def score(self, text: str) -> float:
        """A 0-100 AI-likeness scalar: full weight for AI, half weight for mixed."""
        probabilities = self.class_probabilities(text)
        ai = probabilities.get(AI, 0.0)
        mixed = probabilities.get(MIXED, 0.0)
        return round(min(100.0, max(0.0, (ai + 0.5 * mixed) * 100.0)), 2)

    @property
    def cutoffs(self) -> dict[str, float]:
        return {**DEFAULT_CUTOFFS, **(self.metadata.get("cutoffs") or {})}


def model_dir() -> Path:
    return Path(os.environ.get("HUMANISEAI_MODEL_DIR", str(DEFAULT_MODEL_DIR)))


def load_trained_detector(directory: Path | None = None) -> TrainedDetector | None:
    directory = directory or model_dir()
    model_path = directory / "model.joblib"
    metadata_path = directory / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        return None
    try:
        import joblib
    except ImportError:
        return None
    model = joblib.load(model_path)
    vectorizer_path = directory / "vectorizer.joblib"
    vectorizer = joblib.load(vectorizer_path) if vectorizer_path.exists() else None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return TrainedDetector(vectorizer=vectorizer, model=model, metadata=metadata)


def _normalise_label(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in _HUMAN_LABELS:
        return HUMAN
    if lowered in _MIXED_LABELS:
        return MIXED
    if lowered in _AI_LABELS:
        return AI
    raise ValueError(f"Unrecognised label {value!r}; use human/mixed/ai or 0/1/2")


def _read_rows(csv_path: str | Path, text_column: str, label_column: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if text_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing text column {text_column!r}")
        if label_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing label column {label_column!r}")
        for row in reader:
            text = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip()
            if text and label:
                rows.append((text, _normalise_label(label)))
    return rows


def fit_classifier(features, labels: list[str], seed: int, calibrate: bool):
    """Fit a class-balanced logistic regression, optionally calibrated."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression

    estimator = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    smallest_class = min(Counter(labels).values()) if labels else 0
    if not calibrate or smallest_class < 2:
        estimator.fit(features, labels)
        return estimator, {"calibrated": False}
    try:
        cv = min(3, smallest_class)
        calibrated = CalibratedClassifierCV(estimator, method="sigmoid", cv=cv)
        calibrated.fit(features, labels)
        return calibrated, {"calibrated": True, "method": "sigmoid", "cv": cv}
    except (ValueError, RuntimeError):
        estimator.fit(features, labels)
        return estimator, {"calibrated": False, "reason": "calibration failed; using raw logistic regression"}


def save_detector(destination: str | Path, vectorizer, model, metadata: dict) -> Path:
    """Persist the served detector artifacts under ``destination``."""
    import joblib

    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "model.joblib")
    joblib.dump(vectorizer, path / "vectorizer.joblib")
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def train_from_csv(
    csv_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    seed: int = 42,
    ngram_max_features: int = 20_000,
    calibrate: bool = True,
) -> dict:
    """Train and evaluate a local detector from a labelled CSV file."""
    try:
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        from sklearn.model_selection import train_test_split
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Training requires scikit-learn and joblib. Install with: "
            "pip install 'humaniseai[ml]'"
        ) from exc

    from detection_engine.vectorizers import build_feature_union

    rows = _read_rows(csv_path, text_column, label_column)
    if len(rows) < 20:
        raise ValueError("At least 20 labelled rows are required for a meaningful split")
    present = {label for _, label in rows}
    if len(present) < 2:
        raise ValueError("Training data must contain at least two of: human, mixed, ai")

    texts = [row[0] for row in rows]
    targets = [row[1] for row in rows]
    stratify = targets if min(Counter(targets).values()) >= 2 else None
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, targets, test_size=test_size, random_state=seed, stratify=stratify
    )
    vectorizer = build_feature_union(ngram_max_features=ngram_max_features)
    train_features = vectorizer.fit_transform(train_texts)
    test_features = vectorizer.transform(test_texts)

    model, calibration_info = fit_classifier(train_features, train_labels, seed, calibrate)
    predictions = model.predict(test_features)
    report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
    per_class = {
        name: {
            "precision": round(float(report[name]["precision"]), 4),
            "recall": round(float(report[name]["recall"]), 4),
            "f1": round(float(report[name]["f1-score"]), 4),
            "support": int(report[name]["support"]),
        }
        for name in sorted(present)
        if name in report
    }
    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "f1_macro": round(float(f1_score(test_labels, predictions, average="macro", zero_division=0)), 4),
        "per_class": per_class,
        "test_examples": len(test_labels),
        "train_examples": len(train_labels),
        "calibration": calibration_info,
    }
    destination = Path(output_dir) if output_dir else model_dir()
    metadata = {
        "name": "HAI-DX",
        "version": "0.2-classical",
        "algorithm": "logistic_regression",
        "features": "style + word/word-pair n-grams",
        "classes": sorted(present),
        "cutoffs": DEFAULT_CUTOFFS,
        "feature_count": int(train_features.shape[1]),
        "ngram_max_features": ngram_max_features,
        "metrics": metrics,
        "text_column": text_column,
        "label_column": label_column,
        "seed": seed,
        "note": "Metrics are from a single stratified holdout split; validate externally.",
    }
    save_detector(destination, vectorizer, model, metadata)
    return metadata
