from __future__ import annotations

from rank_bm25 import BM25Okapi

from ..types import Chunk, Hit
from .base import to_hits, tokenize


class BM25Retriever:
    """Lexical retrieval. Strong on exact figures, tickers and named sections."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return to_hits(self.chunks, self.bm25.get_scores(tokenize(query)), k)
