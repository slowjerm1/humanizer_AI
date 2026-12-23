"""Built-in word-pattern classifier: which words and word pairs a text uses.

A logistic regression over TF-IDF word and word-pair weights, trained by
``training/scripts/train_compact_detector.py`` on the same texts as the compact
transformer. It is stored as plain arrays, so scikit-learn is not needed.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from detection_engine.compact_transformer import normalise

RESOURCE = Path(__file__).parent / "resources" / "word_model.npz"
TOKEN = r"[^\W\d_]+|[^\w\s]"
_TOKEN_RE = re.compile(TOKEN)


class WordModel:
    """Has the same ``score`` and ``metadata`` interface as ``TrainedDetector``."""

    bundled = True

    def __init__(self, path: Path = RESOURCE) -> None:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            self.metadata: dict[str, Any] = json.loads(str(archive["meta"]))
            self.intercept = float(archive["intercept"])
            weights = zip(archive["idf"].tolist(), archive["coef"].tolist(), strict=True)
            self.weights = dict(zip(str(archive["terms"]).split("\n"), weights, strict=True))

    def logit(self, text: str) -> float:
        tokens = _TOKEN_RE.findall(normalise(text).lower())
        counts = Counter(tokens)
        counts.update(f"{first} {second}" for first, second in zip(tokens, tokens[1:], strict=False))
        total = length = 0.0
        for term, count in counts.items():
            entry = self.weights.get(term)
            if entry:
                value = (1.0 + math.log(count)) * entry[0]
                length += value * value
                total += value * entry[1]
        return self.intercept + (total / math.sqrt(length) if length else 0.0)

    def score(self, text: str) -> float:
        return 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, self.logit(text)))))


@lru_cache(maxsize=1)
def load_word_model() -> WordModel | None:
    try:
        return WordModel()
    except (ImportError, OSError, KeyError, ValueError):
        return None
