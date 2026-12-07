from __future__ import annotations

from ..types import Hit
from .base import Retriever


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60, top_n: int = 10) -> list[Hit]:
    """RRF: score(d) = sum over lists of 1 / (k + rank(d)).

    Rank-based, so it needs no score calibration between BM25 and cosine similarity.
    k=60 is the constant from Cormack et al. (2009).
    """
    scores: dict[str, float] = {}
    chunk_by_id = {}
    for hits in result_lists:
        for h in hits:
            cid = h.chunk.chunk_id
            chunk_by_id[cid] = h.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + h.rank)
    order = sorted(scores, key=lambda c: -scores[c])[:top_n]
    return [Hit(chunk_by_id[c], scores[c], r + 1) for r, c in enumerate(order)]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], candidates: int = 30):
        self.retrievers = retrievers
        self.candidates = candidates

    def search(self, query: str, k: int = 10) -> list[Hit]:
        lists = [r.search(query, self.candidates) for r in self.retrievers]
        return reciprocal_rank_fusion(lists, top_n=k)
