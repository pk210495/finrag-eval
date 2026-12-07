from __future__ import annotations

import logging
import os

import numpy as np

from ..types import Chunk, Hit
from .base import to_hits

log = logging.getLogger(__name__)


class _LSAEncoder:
    """Offline fallback encoder (TF-IDF + truncated SVD). Lets CI run with no model download."""

    name = "lsa"

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(texts)
        dims = max(2, min(256, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=0).fit(X)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.svd.transform(self.vec.transform(texts))


class _STEncoder:
    """sentence-transformers encoder, e.g. BAAI/bge-small-en-v1.5 (pip install '.[models]')."""

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]) -> None:  # pretrained: nothing to fit
        pass

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64))


def build_encoder(model: str | None = None):
    model = model or os.getenv("FINRAG_EMBED_MODEL", "lsa")
    if model == "lsa":
        return _LSAEncoder()
    try:
        return _STEncoder(model)
    except ImportError:
        log.warning("sentence-transformers not installed; falling back to LSA encoder")
        return _LSAEncoder()


class DenseRetriever:
    """Cosine-similarity retrieval over an in-memory matrix.

    In production this matrix lives in OpenSearch k-NN (HNSW); see finrag/stores/opensearch.py.
    In memory, exact search over 100k x 384 float32 vectors is ~150 MB and a few ms per query.
    """

    name = "dense"

    def __init__(self, chunks: list[Chunk], model: str | None = None):
        self.chunks = chunks
        self.encoder = build_encoder(model)
        texts = [c.text for c in chunks]
        self.encoder.fit(texts)
        self.matrix = self._norm(self.encoder.encode(texts))

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=np.float32)
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self._norm(self.encoder.encode([query]))[0]
        return to_hits(self.chunks, self.matrix @ q, k)
