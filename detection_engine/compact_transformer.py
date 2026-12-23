"""A small transformer detector that ships with the app and runs anywhere.

The larger detectors need PyTorch, a download and several hundred megabytes of
RAM. This one is a six-layer MiniLM encoder fine-tuned on labelled human and AI
writing (``training/scripts/train_compact_detector.py``). Its weights are stored
as 8-bit integers in ``resources/compact_detector.npz`` and evaluated with NumPy
alone, so it works offline and needs about 150 MB of memory.

A text is read in overlapping windows, so a long document is judged as a whole
rather than by its first page.
"""

from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

MODEL_ID = "HAI-Compact (MiniLM)"
RESOURCE = Path(__file__).parent / "resources" / "compact_detector.npz"

MIN_WORDS = 40
WINDOW_TOKENS = 190
WINDOW_STRIDE = 140
MAX_WINDOWS = 32

_LOCK = threading.Lock()
_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " ", "…": "..."})


def normalise(text: str) -> str:
    """Remove layout and typography so that only the wording is judged.

    Curly quotes, long dashes and line breaks depend on the editor a text was
    pasted from. Training applies this too, so the model cannot learn them.
    """
    text = unicodedata.normalize("NFKC", text.translate(_QUOTES)).translate(_QUOTES)
    text = re.sub(r"``|''", '"', text)
    text = re.sub(r"[*#_`]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([.,;:!?)])", r"\1", text).strip()


class WordPiece:
    """The uncased BERT tokenizer, reduced to what inference needs."""

    def __init__(self, vocabulary: list[str]) -> None:
        self.ids = {token: index for index, token in enumerate(vocabulary)}
        self.unknown = self.ids["[UNK]"]
        self.start = self.ids["[CLS]"]
        self.end = self.ids["[SEP]"]

    @staticmethod
    def _split(text: str) -> list[str]:
        text = "".join(char for char in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(char) != "Mn")
        return re.findall(r"[^\W_]+|[^\w\s]|_", text)

    def encode(self, text: str) -> list[int]:
        output: list[int] = []
        for word in self._split(text):
            pieces: list[int] = []
            start = 0
            while start < len(word) and len(word) <= 100:
                end = len(word)
                while end > start:
                    piece = self.ids.get(("##" if start else "") + word[start:end])
                    if piece is not None:
                        break
                    end -= 1
                if end == start:
                    pieces = []
                    break
                pieces.append(piece)
                start = end
            output.extend(pieces or [self.unknown])
        return output


class CompactDetector:
    """BERT encoder, mean pooling and one logistic output."""

    def __init__(self, path: Path = RESOURCE) -> None:
        import numpy as np

        self.np = np
        with np.load(path, allow_pickle=False) as archive:
            self.meta: dict[str, Any] = json.loads(str(archive["meta"]))
            self.tokenizer = WordPiece(str(archive["vocabulary"]).split("\n"))
            self.weights = {}
            for name in archive.files:
                if name.startswith("w:"):
                    value = archive[name].astype(np.float32)
                    scale = f"s:{name[2:]}"
                    self.weights[name[2:]] = value * archive[scale] if scale in archive.files else value

    def _gelu(self, x):
        np = self.np
        z = np.abs(x) * np.float32(0.70710678)
        t = 1.0 / (1.0 + np.float32(0.3275911) * z)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        erf = np.sign(x) * (1.0 - poly.astype(np.float32) * np.exp(-z * z))
        return (0.5 * x * (1.0 + erf)).astype(np.float32)

    def _norm(self, x, name: str):
        np = self.np
        mean = x.mean(-1, keepdims=True)
        spread = np.sqrt(((x - mean) ** 2).mean(-1, keepdims=True) + 1e-12)
        return (x - mean) / spread * self.weights[f"{name}.weight"] + self.weights[f"{name}.bias"]

    def _dense(self, x, name: str):
        return x @ self.weights[f"{name}.weight"].T + self.weights[f"{name}.bias"]

    def logit(self, ids: list[int]) -> float:
        """Raw score for one window: above zero leans AI, below leans human."""
        np, w = self.np, self.weights
        ids = [self.tokenizer.start, *ids[:WINDOW_TOKENS], self.tokenizer.end]
        length, heads = len(ids), int(self.meta["heads"])
        x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][:length]
        x = self._norm(x + w["embeddings.token_type_embeddings.weight"][0], "embeddings.LayerNorm")
        size = x.shape[-1] // heads

        def split(value):
            return value.reshape(length, heads, size).transpose(1, 0, 2)

        for layer in range(int(self.meta["layers"])):
            base = f"encoder.layer.{layer}"
            query = split(self._dense(x, f"{base}.attention.self.query"))
            key = split(self._dense(x, f"{base}.attention.self.key"))
            value = split(self._dense(x, f"{base}.attention.self.value"))
            scores = query @ key.transpose(0, 2, 1) / np.float32(size**0.5)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            scores /= scores.sum(-1, keepdims=True)
            context = (scores @ value).transpose(1, 0, 2).reshape(length, -1)
            x = self._norm(x + self._dense(context, f"{base}.attention.output.dense"), f"{base}.attention.output.LayerNorm")
            hidden = self._gelu(self._dense(x, f"{base}.intermediate.dense"))
            x = self._norm(x + self._dense(hidden, f"{base}.output.dense"), f"{base}.output.LayerNorm")
        return float((x.mean(0) @ w["classifier.weight"].T + w["classifier.bias"])[0])

    def windows(self, text: str) -> list[list[int]]:
        ids = self.tokenizer.encode(normalise(text))
        if len(ids) <= WINDOW_TOKENS:
            return [ids]
        starts = list(range(0, len(ids) - WINDOW_TOKENS, WINDOW_STRIDE)) + [len(ids) - WINDOW_TOKENS]
        if len(starts) > MAX_WINDOWS:  # sample a very long document evenly
            step = (len(starts) - 1) / (MAX_WINDOWS - 1)
            starts = [starts[round(index * step)] for index in range(MAX_WINDOWS)]
        return [ids[start:start + WINDOW_TOKENS] for start in starts]

    def document_logit(self, text: str) -> tuple[float, int]:
        values = [self.logit(window) for window in self.windows(text)]
        return sum(values) / len(values), len(values)


@lru_cache(maxsize=1)
def _load() -> CompactDetector:
    return CompactDetector()


def loaded() -> bool:
    return _load.cache_info().currsize > 0


def available() -> bool:
    """True when the bundled weights and NumPy are both present."""
    import importlib.util

    return RESOURCE.exists() and importlib.util.find_spec("numpy") is not None


def metadata() -> dict[str, Any]:
    if not available():
        return {}
    with _LOCK:
        return dict(_load().meta)


@lru_cache(maxsize=256)
def _logit(text: str) -> tuple[float, int]:
    with _LOCK:
        return _load().document_logit(text)


def document_logit(text: str) -> float:
    """Raw score for a text of any length."""
    return _logit(text)[0]


def score_text(text: str) -> dict[str, Any]:
    """AI probability from 0 to 100, or ``score: None`` with the reason."""
    result: dict[str, Any] = {"available": available(), "model": MODEL_ID, "score": None}
    if not result["available"]:
        return {**result, "note": "Needs NumPy. Install with: pip install -e '.[ml]'."}
    if len(text.split()) < MIN_WORDS:
        return {**result, "note": f"Needs at least {MIN_WORDS} words for a stable estimate."}
    try:
        logit, windows = _logit(text)
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break /detect
        return {**result, "error": str(exc), "note": f"The bundled detector could not run: {exc}"}
    score = 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
    return {**result, "score": round(score, 1), "logit": logit, "bundled": True, "windows": windows,
            "note": "Bundled detector, trained on labelled human and AI writing. Runs offline."}
