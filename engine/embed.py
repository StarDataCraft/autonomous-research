"""Sentence embeddings on ONNX (no PyTorch), with a TF-IDF fallback that needs no download."""
from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Sequence

import numpy as np

from .query import _BREAKS, stem, words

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
    """Shared words, weighted by how rare they are on arXiv, hashed into a fixed space so separate calls are comparable."""

    name = "TF-IDF"
    size = 4096

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        from .analyze import _background  # imported late: analyze does not need embeddings to load

        df = _background()
        out = np.zeros((len(texts), self.size), dtype=np.float32)
        for row, text in zip(out, texts):
            toks = [stem(w) for w in words(text) if w not in _BREAKS and len(w) > 2]
            grams = Counter(toks)
            grams.update(" ".join(p) for p in zip(toks, toks[1:]))
            for gram, n in grams.items():
                rarity = min(math.log(1e4 / max(1, df.get(w, 1))) for w in gram.split())
                row[zlib.crc32(gram.encode()) % self.size] += (1 + math.log(n)) * max(0.1, rarity)
        return _unit(out)


def load(prefer_onnx: bool = True):
    if prefer_onnx:
        try:
            return OnnxEmbedder()
        except Exception:  # no network, no disk, unsupported CPU: the app still has to work
            pass
    return TfidfEmbedder()
