import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.ingest.chunker import Chunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized_corpus = [_tokenize(c.text) for c in chunks]
        self.index = BM25Okapi(tokenized_corpus) if chunks else None

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if not self.index or not self.chunks:
            return []
        scores = self.index.get_scores(_tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(scores[i])) for i in ranked_indices]
