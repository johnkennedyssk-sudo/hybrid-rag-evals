import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.ingest.chunker import Chunk
from src.retrieval.bm25 import ScoredChunk


class DenseRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device=device)
        self.index: faiss.IndexFlatIP | None = None

        if chunks:
            texts = [c.text for c in chunks]
            with torch.inference_mode():
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)

            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if self.index is None or not self.chunks:
            return []

        with torch.inference_mode():
            query_vec = self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)
        results: list[ScoredChunk] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append(ScoredChunk(chunk=self.chunks[int(idx)], score=float(score)))
        return results
