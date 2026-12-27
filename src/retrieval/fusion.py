from src.retrieval.bm25 import ScoredChunk


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[ScoredChunk]:
    scores_by_id: dict[str, float] = {}
    chunks_by_id: dict[str, ScoredChunk] = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item.chunk.chunk_id
            scores_by_id[chunk_id] = scores_by_id.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if chunk_id not in chunks_by_id:
                chunks_by_id[chunk_id] = item

    merged = sorted(scores_by_id.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [
        ScoredChunk(chunk=chunks_by_id[chunk_id].chunk, score=fused_score)
        for chunk_id, fused_score in merged
    ]
