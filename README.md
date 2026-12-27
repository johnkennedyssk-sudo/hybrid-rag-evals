# Hybrid RAG Evals

Reproducible hybrid retrieval and cross-encoder reranking microservice with offline evaluation gates and CI enforcement. Built with FastAPI and Pydantic to pair with rag-faithfulness-guard as the first half of a grounded RAG pipeline.

---

## Executive Summary

- Problem solved: Combines lexical and dense retrieval with rank fusion and cross-encoder reranking so downstream guardrails receive high-precision evidence.
- Architecture: 6-stage pipeline (Chunking -> BM25 -> FAISS Dense -> RRF Fusion -> Cross-Encoder Rerank -> FastAPI) exposed over GET /health and POST /retrieve.
- Engineering rigor: Deterministic chunk IDs, score-scale-safe fusion, typed API contracts, and CI-enforced Recall@5, MRR@10, and latency thresholds.
- Latest reranker benchmark: Recall@5 = 1.00 (gate >= 0.75), MRR@10 = 1.00 (gate >= 0.70), p95 latency = 28.71 ms (gate <= 2000.0 ms).

---

## Architecture & Stage Breakdown

1. Ingestion & Chunking (src/ingest/chunker.py): Splits raw documents into sliding-window character chunks with configurable overlap and assigns deterministic doc_id::cN identifiers. Deterministic IDs keep citations, regression baselines, and cache keys stable across re-runs.
2. Lexical Retrieval (src/retrieval/bm25.py): Runs BM25Okapi over lowercase alphanumeric tokens. Exact keyword matching catches identifiers, error codes, API names, and rare terms that embedding models can blur.
3. Dense Retrieval (src/retrieval/dense.py): Encodes chunks and queries with normalized sentence-transformers/all-MiniLM-L6-v2 embeddings indexed in FAISS IndexFlatIP. Semantic similarity handles paraphrases and conceptual queries where lexical overlap is weak.
4. Reciprocal Rank Fusion (src/retrieval/fusion.py): Merges ranked BM25 and dense candidate lists using 1 / (rrf_k + rank). Rank-based fusion avoids calibrating raw BM25 scores against cosine or inner-product similarities.
5. Cross-Encoder Reranking (src/retrieval/reranker.py): Rescores the top fused candidates jointly with cross-encoder/ms-marco-MiniLM-L-6-v2. Full query-document cross-attention improves top-k ordering more accurately than bi-encoder dot products alone.
6. Serving API (src/api/app.py): Exposes GET /health for liveness checks and POST /retrieve for typed candidate retrieval requests and ranked responses.

---

## Pipeline Flow

```text
Query + Corpus
      |
      +--> Chunking (doc_id::cN)
      |        |
      |        +--> BM25Okapi (lexical)       --\
      |        |                                 +--> RRF Fusion --> Cross-Encoder Rerank --> POST /retrieve
      |        +--> FAISS IndexFlatIP (dense) --/
