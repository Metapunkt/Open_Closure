"""Optional text encoder (TF-IDF + Truncated-SVD / LSA) for building ClosureExamples from text.

Lightweight and credential-free. The core ClosureRouter is encoder-agnostic — you can supply any
vectors you like (your own embeddings, a transformer, etc.). This is just a convenience so the
text demos run out of the box. Requires scikit-learn.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


class TextEncoder:
    def __init__(self, dim: int = 64, ngram_max: int = 2, min_df: int = 1, seed: int = 0) -> None:
        self.dim = dim
        self.ngram_max = ngram_max
        self.min_df = min_df
        self.seed = seed
        self._tfidf = None
        self._svd = None

    def fit(self, texts: Sequence[str]) -> "TextEncoder":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        self._tfidf = TfidfVectorizer(
            ngram_range=(1, self.ngram_max), min_df=self.min_df, sublinear_tf=True
        )
        X = self._tfidf.fit_transform(list(texts))
        n_comp = min(self.dim, X.shape[1] - 1, X.shape[0] - 1)
        n_comp = max(1, n_comp)
        self._svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        self._svd.fit(X)
        self._n_comp = n_comp
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if self._tfidf is None or self._svd is None:
            raise RuntimeError("call fit() before transform()")
        X = self._tfidf.transform(list(texts))
        Z = self._svd.transform(X).astype(np.float32)
        norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        Z = Z / norms
        if self._n_comp < self.dim:  # pad to fixed width
            Z = np.pad(Z, ((0, 0), (0, self.dim - self._n_comp)))
        return Z

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)
