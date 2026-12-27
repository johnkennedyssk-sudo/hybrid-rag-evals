```markdown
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

```

---

## Evaluation & CI Gates

Measured in rerank mode via evals/run_retrieval_eval.py --mode rerank --check-thresholds evals/thresholds.json:

| Metric | What It Measures | CI Gate | Measured | Status |
| --- | --- | --- | --- | --- |
| Recall@5 | Whether at least one relevant chunk appears in the top 5 results | >= 0.75 | 1.00 | Pass |
| MRR@10 | How high the first relevant chunk ranks within the top 10 results | >= 0.70 | 1.00 | Pass |
| p95 Retrieval Latency | Tail end-to-end retrieval time across evaluation queries | <= 2000.0 ms | 28.71 ms | Pass |

Why CI gates matter: Offline metrics catch silent regressions when changing chunk sizes, overlap, rrf_k, embedding models, or reranker cutoffs before code reaches main.

---

## Quickstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH=.

ruff check src tests evals
pytest -q
python evals/run_retrieval_eval.py --mode rerank --check-thresholds evals/thresholds.json
uvicorn src.api.app:app --reload

```

---

## Tradeoffs & Next Steps

* Two-stage ranking over single-index search: Bi-encoders and BM25 scale cheaply across large corpora, while cross-encoder reranking is more expensive per pair. Running reranking only on fused top-k candidates balances precision and latency.
* Character chunking vs. structure-aware splitting: Fixed-window chunking is simple and predictable, though Markdown/code-aware boundaries can reduce split sentences on technical docs.
* Next steps: Add an end-to-end integration test piping POST /retrieve output into rag-faithfulness-guard (POST /answer), document request/response JSON schemas, and add a LICENSE file.

```

```
