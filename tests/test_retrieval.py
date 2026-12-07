from finrag.retrieval import BM25Retriever, reciprocal_rank_fusion
from finrag.types import Chunk, Hit


def _hit(cid, rank):
    return Hit(Chunk(cid, "d", "c", "s", cid), 0.0, rank)


def test_rrf_rewards_agreement():
    a = [_hit("x", 1), _hit("y", 2), _hit("z", 3)]
    b = [_hit("y", 1), _hit("x", 3), _hit("w", 2)]
    fused = reciprocal_rank_fusion([a, b], top_n=4)
    assert [h.chunk.chunk_id for h in fused][:2] in (["x", "y"], ["y", "x"])
    assert [h.rank for h in fused] == [1, 2, 3, 4]


def test_bm25_finds_exact_figure(chunks):
    hits = BM25Retriever(chunks).search("free cash flow Kestrel", k=3)
    assert hits[0].chunk.doc_id == "kestrel_fy2025"
    assert hits[0].chunk.section == "Liquidity"


def test_hybrid_rerank_gold_in_top5(pipe):
    hits = pipe.retrieve("What share of Aravalli's raw material costs is palm oil, wheat and milk?")
    assert any(h.chunk.doc_id == "aravalli_fy2025" and h.chunk.section == "Risk Factors" for h in hits)
