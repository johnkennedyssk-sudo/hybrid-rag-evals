from src.ingest.chunker import Chunk
from src.retrieval.bm25 import ScoredChunk
from src.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_boosts_overlapping_chunks():
    c1 = Chunk("a.md", "a.md::c0", "alpha")
    c2 = Chunk("b.md", "b.md::c0", "beta")
    c3 = Chunk("c.md", "c.md::c0", "gamma")

    bm25_results = [
        ScoredChunk(c2, 10.0),
        ScoredChunk(c1, 8.0),
    ]
    dense_results = [
        ScoredChunk(c1, 0.9),
        ScoredChunk(c3, 0.7),
    ]

    fused = reciprocal_rank_fusion([bm25_results, dense_results], rrf_k=60, top_k=3)
    assert fused[0].chunk.chunk_id == "a.md::c0"
    assert len(fused) == 3
