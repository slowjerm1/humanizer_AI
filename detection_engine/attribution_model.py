"""Optional trained model-attribution classifier.

The shipped :func:`detection_engine.heuristics.attribution` is a deliberately
weak, cue-based impression that never names a model. When a labelled corpus of
per-generator samples is supplied, this module trains a real multi-class
classifier over the same linguistic features and reports honest holdout metrics
per class. It names the most likely generator *with a measured confidence*, and
remains clearly labelled as a statistical estimate rather than proof.

Because instruction-tuned models converge stylistically, accuracy is bounded;
the metadata records the real number so the UI never overstates it.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

from detection_engine.features import extract_features

DEFAULT_ATTRIBUTION_MODEL = "attribution_model.joblib"
DEFAULT_ATTRIBUTION_VECTORIZER = "attribution_vectorizer.joblib"
DEFAULT_ATTRIBUTION_METADATA = "attribution_metadata.json"


def _model_dir(directory: Path | None = None) -> Path:
    base = Path(directory or os.environ.get("HUMANISEAI_MODEL_DIR", "models"))
    return base / "detection_models"


def _feature_dict(text: str) -> dict[str, float]:
    return {key: float(value) for key, value in extract_features(text).to_dict().items()}


@dataclass
class AttributionModel:
    vectorizer: object
    model: object
    metadata: dict

    @property
    def classes(self) -> list[str]:
        return list(self.metadata.get("classes", []))

    def predict(self, text: str) -> list[dict]:
        features = self.vectorizer.transform([_feature_dict(text)])
        probabilities = self.model.predict_proba(features)[0]
        ranked = sorted(
            (
                {"model": label, "probability": round(float(prob), 4)}
                for label, prob in zip(self.model.classes_, probabilities)
            ),
            key=lambda item: item["probability"],
            reverse=True,
        )
        return ranked


def load_attribution_model(directory: Path | None = None) -> AttributionModel | None:
    base = _model_dir(directory)
    model_path = base / DEFAULT_ATTRIBUTION_MODEL
    vectorizer_path = base / DEFAULT_ATTRIBUTION_VECTORIZER
    metadata_path = base / DEFAULT_ATTRIBUTION_METADATA
    if not (model_path.exists() and vectorizer_path.exists() and metadata_path.exists()):
        return None
    try:
        import joblib

        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return None
    return AttributionModel(vectorizer=vectorizer, model=model, metadata=metadata)


def train_attribution_from_csv(
    csv_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    output_dir: Path | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Train a multi-class generator-attribution model from a labelled CSV.

    The label column holds the generator name (for example ``gpt``, ``claude``,
    ``gemini``, ``llama`` or ``human``). At least three classes and 90 rows are
    required for a meaningful fit.
    """
    try:
        import joblib
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import train_test_split
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Attribution training requires scikit-learn and joblib. "
            "Install with: pip install 'humaniseai[ml]'"
        ) from exc

    rows: list[tuple[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if text_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing text column {text_column!r}")
        if label_column not in (reader.fieldnames or []):
            raise ValueError(f"CSV is missing label column {label_column!r}")
        for row in reader:
            text = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip().lower()
            if text and label:
                rows.append((text, label))
    if len(rows) < 90:
        raise ValueError("At least 90 labelled rows are required to train attribution")
    classes = sorted({label for _, label in rows})
    if len(classes) < 3:
        raise ValueError("Attribution needs at least 3 distinct generators (classes)")

    texts = [row[0] for row in rows]
    targets = [row[1] for row in rows]
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, targets, test_size=test_size, random_state=seed, stratify=targets
    )
    vectorizer = DictVectorizer(sparse=True)
    train_features = vectorizer.fit_transform(_feature_dict(text) for text in train_texts)
    test_features = vectorizer.transform(_feature_dict(text) for text in test_texts)
    model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    matrix = confusion_matrix(test_labels, predictions, labels=classes)
    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "macro_f1": round(float(f1_score(test_labels, predictions, average="macro", zero_division=0)), 4),
        "classes": classes,
        "per_class_support": {label: targets.count(label) for label in classes},
        "confusion_matrix": [[int(value) for value in row] for row in matrix],
        "test_examples": len(test_labels),
        "train_examples": len(train_labels),
    }
    destination = _model_dir(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / DEFAULT_ATTRIBUTION_MODEL)
    joblib.dump(vectorizer, destination / DEFAULT_ATTRIBUTION_VECTORIZER)
    metadata = {
        "name": "HAI-Attribution",
        "version": "0.1-trained",
        "algorithm": "multinomial_logistic_regression",
        "feature_count": len(vectorizer.feature_names_),
        "classes": classes,
        "metrics": metrics,
        "seed": seed,
        "note": (
            "Generator attribution is a statistical estimate. Instruction-tuned "
            "models converge stylistically, so treat low-confidence results as "
            "indeterminate."
        ),
    }
    (destination / DEFAULT_ATTRIBUTION_METADATA).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
