from __future__ import annotations

import logging
import os

from ..types import Hit
from .base import tokenize

log = logging.getLogger(__name__)


class Reranker:
    """Second-stage scorer over the fused candidates."""

    name = "none"

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        return hits[:k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder (e.g. BAAI/bge-reranker-base). Reads query and passage jointly: slower, more precise."""

    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.model = CrossEncoder(model)

    def rerank(self, query, hits, k):
        scores = self.model.predict([(query, h.chunk.text) for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))[:k]
        return [Hit(hits[i].chunk, float(scores[i]), r + 1) for r, i in enumerate(order)]


class LexicalOverlapReranker(Reranker):
    """Offline fallback: query-term coverage plus a section-title bonus. Used in CI."""

    name = "overlap"

    def rerank(self, query, hits, k):
        q = set(tokenize(query))

        def score(h: Hit) -> float:
            body = set(tokenize(h.chunk.text))
            sect = set(tokenize(h.chunk.section))
            cover = len(q & body) / (len(q) or 1)
            return cover + 0.15 * len(q & sect) + 0.05 * h.score

        ranked = sorted(hits, key=score, reverse=True)[:k]
        return [Hit(h.chunk, score(h), r + 1) for r, h in enumerate(ranked)]


def build_reranker(name: str | None = None) -> Reranker:
    name = name or os.getenv("FINRAG_RERANKER", "overlap")
    if name in ("", "none"):
        return Reranker()
    if name == "overlap":
        return LexicalOverlapReranker()
    try:
        return CrossEncoderReranker(name)
    except ImportError:
        log.warning("sentence-transformers not installed; using lexical reranker")
        return LexicalOverlapReranker()
