"""Trainable feature extraction for the local detection classifier.

Two signal families are combined into a single sparse matrix:

* the interpretable style features from :mod:`detection_engine.features`
  (sentence length, function-word ratio, nominalisation, ...), and
* a bag of the most common words and word pairs (1-2 grams), the surface
  vocabulary cue a purely style-based model misses.

The transformer is defined at module level so a fitted pipeline can be
persisted with joblib and reloaded by the service without the training code.
scikit-learn is imported here, not in ``features`` or ``service``, so the
runtime stays dependency-free when no trained model is on file.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from detection_engine.features import extract_features

DEFAULT_NGRAM_MAX_FEATURES = 20_000


class StyleFeatures(BaseEstimator, TransformerMixin):
    """Map raw text to the interpretable style-feature dictionaries."""

    def fit(self, X, y=None):  # noqa: N803 - scikit-learn API
        return self

    def transform(self, X):  # noqa: N803 - scikit-learn API
        return [
            {key: float(value) for key, value in extract_features(text).to_dict().items()}
            for text in X
        ]


def build_feature_union(
    ngram_max_features: int = DEFAULT_NGRAM_MAX_FEATURES,
    min_df: int = 2,
    ngram_range: tuple[int, int] = (1, 2),
) -> FeatureUnion:
    """Style features plus word/word-pair counts as one sparse matrix."""
    return FeatureUnion(
        [
            (
                "style",
                Pipeline([("extract", StyleFeatures()), ("dict", DictVectorizer(sparse=True))]),
            ),
            (
                "ngrams",
                CountVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=ngram_range,
                    max_features=ngram_max_features,
                    min_df=min_df,
                    token_pattern=r"[A-Za-z][A-Za-z'\-]+",
                ),
            ),
        ]
    )
