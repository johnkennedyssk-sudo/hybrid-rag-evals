from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.ingest.chunker import Chunk, load_and_chunk_dir
from src.retrieval.bm25 import BM25Retriever, ScoredChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank"


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float


class RetrieveResponse(BaseModel):
    mode: str
    results: list[RetrievedChunk]


def _serialize(items: list[ScoredChunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            doc_id=item.chunk.doc_id,
            chunk_id=item.chunk.chunk_id,
            text=item.chunk.text,
            score=item.score,
        )
        for item in items
    ]


def create_app(docs_dir: Path = Path("data/sample_docs")) -> FastAPI:
    state: dict[str, object] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        chunks: list[Chunk] = load_and_chunk_dir(docs_dir)
        state["chunks"] = chunks
        state["bm25"] = BM25Retriever(chunks)
        state["dense"] = DenseRetriever(chunks, device="cpu")
        state["reranker"] = CrossEncoderReranker(device="cpu")
        yield
        state.clear()

    app = FastAPI(title="Hybrid RAG Retrieval API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, object]:
        chunks = state.get("chunks") or []
        return {"status": "ok", "chunks_indexed": len(chunks)}

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(req: RetrieveRequest) -> RetrieveResponse:
        bm25: BM25Retriever = state["bm25"]  # type: ignore[assignment]
        dense: DenseRetriever = state["dense"]  # type: ignore[assignment]
        reranker: CrossEncoderReranker = state["reranker"]  # type: ignore[assignment]

        if req.mode == "bm25":
            results = bm25.search(req.query, top_k=req.top_k)
        elif req.mode == "dense":
            results = dense.search(req.query, top_k=req.top_k)
        elif req.mode == "hybrid":
            b_res = bm25.search(req.query, top_k=max(req.top_k * 2, 10))
            d_res = dense.search(req.query, top_k=max(req.top_k * 2, 10))
            results = reciprocal_rank_fusion([b_res, d_res], top_k=req.top_k)
        else:
            b_res = bm25.search(req.query, top_k=max(req.top_k * 2, 10))
            d_res = dense.search(req.query, top_k=max(req.top_k * 2, 10))
            fused = reciprocal_rank_fusion([b_res, d_res], top_k=max(req.top_k * 2, 10))
            results = reranker.rerank(req.query, fused, top_k=req.top_k)

        return RetrieveResponse(mode=req.mode, results=_serialize(results))

    return app


app = create_app()
