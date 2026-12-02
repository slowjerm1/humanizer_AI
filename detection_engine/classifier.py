"""Optional trained detection classifier.

The platform ships with an interpretable heuristic scorer so it works with
no training data and makes no unverified accuracy claims. When a labelled
CSV is supplied, this module trains a scikit-learn logistic-regression
classifier over the same linguistic features and records honest holdout
metrics. No transformer or third-party LLM is required.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

from detection_engine.features import extract_features

DEFAULT_MODEL_DIR = Path(os.environ.get("HUMANISEAI_MODEL_DIR", "models")) / "detection_models"


def _feature_dict(text: str) -> dict[str, float]:
    return {key: float(value) for key, value in extract_features(text).to_dict().items()}


@dataclass
class TrainedDetector:
    vectorizer: object
    model: object
    metadata: dict

    def score(self, text: str) -> float:
        features = self.vectorizer.transform([_feature_dict(text)])
        probability = self.model.predict_proba(features)[0][1]
        return float(probability * 100.0)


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
    vectorizer = joblib.load(directory / "vectorizer.joblib")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return TrainedDetector(vectorizer=vectorizer, model=model, metadata=metadata)


def _normalise_label(value: str) -> int:
    lowered = value.strip().lower()
    if lowered in {"1", "ai", "ai-generated", "ai_generated", "machine", "machine-generated", "mgt"}:
        return 1
    if lowered in {"0", "human", "human-written", "human_written", "real"}:
        return 0
    raise ValueError(f"Unrecognised label {value!r}; use human/ai or 0/1")


def train_from_csv(
    csv_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Train and evaluate a local detector from a labelled CSV file."""
    try:
        import joblib
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.model_selection import train_test_split
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Training requires scikit-learn and joblib. Install with: "
            "pip install 'humaniseai[ml]'"
        ) from exc

    rows: list[tuple[str, int]] = []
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
    if len(rows) < 20:
        raise ValueError("At least 20 labelled rows are required for a meaningful split")
    labels = {label for _, label in rows}
    if labels != {0, 1}:
        raise ValueError("Training data must contain both human and AI examples")

    texts = [row[0] for row in rows]
    targets = [row[1] for row in rows]
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, targets, test_size=test_size, random_state=seed, stratify=targets
    )
    vectorizer = DictVectorizer(sparse=True)
    train_features = vectorizer.fit_transform(_feature_dict(text) for text in train_texts)
    test_features = vectorizer.transform(_feature_dict(text) for text in test_texts)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "precision": round(float(precision_score(test_labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(test_labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(test_labels, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test_labels, probabilities)), 4),
        "test_examples": len(test_labels),
        "train_examples": len(train_labels),
    }
    destination = Path(output_dir) if output_dir else model_dir()
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / "model.joblib")
    joblib.dump(vectorizer, destination / "vectorizer.joblib")
    metadata = {
        "name": "HAI-DX",
        "version": "0.1-trained",
        "algorithm": "logistic_regression",
        "feature_count": len(vectorizer.feature_names_),
        "metrics": metrics,
        "text_column": text_column,
        "label_column": label_column,
        "seed": seed,
        "note": "Metrics are from a single stratified holdout split; validate externally.",
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata