"""Sentence embeddings on ONNX (no PyTorch), with a TF-IDF fallback that needs no download."""
from __future__ import annotations

from typing import Sequence

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 160 abstracts in about 5 s on two CPU cores


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-9)


class OnnxEmbedder:
    name = MODEL

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(MODEL)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return _unit(np.asarray(list(self._model.embed(list(texts), batch_size=16)), dtype=np.float32))


class TfidfEmbedder:
    """Fitted afresh on every call set, so it must see all texts that will be compared."""

    name = "TF-IDF"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        m = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=20000).fit_transform(list(texts))
        return _unit(np.asarray(m.todense(), dtype=np.float32))


def load(prefer_onnx: bool = True):
    if prefer_onnx:
        try:
            return OnnxEmbedder()
        except Exception:  # no network, no disk, unsupported CPU: the app still has to work
            pass
    return TfidfEmbedder()
