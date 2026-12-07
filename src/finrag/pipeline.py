from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from .chunking import load_corpus
from .citations import is_abstention, parse_citations
from .generate import Generator, build_generator
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Reranker, build_reranker
from .types import Answer, Chunk, Hit

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class PipelineConfig:
    corpus: str = "data/sample/docs"
    mode: str = "hybrid_rerank"
    top_k: int = 5
    candidates: int = 30
    embed_model: str | None = None
    reranker: str | None = None
    generator: str | None = None


class RAGPipeline:
    def __init__(self, cfg: PipelineConfig, chunks: list[Chunk] | None = None,
                 generator: Generator | None = None):
        if cfg.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg = cfg
        self.chunks = chunks or load_corpus(cfg.corpus)
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(self.chunks, cfg.embed_model) if cfg.mode != "bm25" else None
        self.hybrid = HybridRetriever([self.bm25, self.dense], cfg.candidates) if self.dense else None
        self.reranker: Reranker = build_reranker(cfg.reranker) if cfg.mode == "hybrid_rerank" else Reranker()
        self.generator = generator or build_generator(cfg.generator)

    def retrieve(self, question: str) -> list[Hit]:
        k, mode = self.cfg.top_k, self.cfg.mode
        if mode == "bm25":
            return self.bm25.search(question, k)
        if mode == "dense":
            return self.dense.search(question, k)
        if mode == "hybrid":
            return self.hybrid.search(question, k)
        return self.reranker.rerank(question, self.hybrid.search(question, self.cfg.candidates), k)

    async def aanswer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        # Retrieval is CPU-bound; run it off the event loop so slow queries don't block others.
        hits = await asyncio.to_thread(self.retrieve, question)
        text, usage = await self.generator.agenerate(question, hits)
        abstained = is_abstention(text)
        return Answer(question=question, text=text,
                      citations=[] if abstained else parse_citations(text, len(hits)),
                      contexts=hits, abstained=abstained,
                      latency_ms=(time.perf_counter() - t0) * 1000, usage=usage)

    def answer(self, question: str) -> Answer:
        return asyncio.run(self.aanswer(question))
