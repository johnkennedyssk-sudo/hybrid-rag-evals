import torch
from sentence_transformers import CrossEncoder

from src.ingest.chunker import Chunk
from src.retrieval.bm25 import ScoredChunk


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ) -> None:
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        with torch.inference_mode():
            scores = self.model.predict(pairs, show_progress_bar=False)

        rescored: list[ScoredChunk] = [
            ScoredChunk(chunk=c.chunk, score=float(score))
            for c, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]
