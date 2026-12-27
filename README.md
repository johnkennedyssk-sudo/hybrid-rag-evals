# Hybrid RAG Evals

A reproducible **Hybrid RAG + Rerank)* retrieval service with offline evaluation gates and CI enforcement.

## Architecture

1. **Ingestion & Chunking*¨ (crc/ingest/chunker.py): Sliding-window character chunking with overlap and deterministic doc_id::cN IDs.
2. **Lexical Retrieval** (src/retrieval/bm25.py):  ` BM25Okapi ` over lowercase alphanumeric tokens.
3. **Dense Retrieval** (src/retrieval/dense.py): Normalized ` sentence-transformers/all-MiniLM-L6-v2 ` embeddings indexed in FAISS ` IndexFlatIP `.
4. **Reciprocal Rank Fusion** (src/retrieval/fusion.py): Rank-based fusion (`1 / (rrf_k + rank) `) to combine BM25 and dense candidates without score-scale mismatches.
5. **Cross-Encoder Reranking*ª (src/retrieval/reranker.py): ` cross-encoder/ms-marco-MiniLM-L-6-v2 ` rescoring over top fused candidates.
6. **Serving API** (src/api/app.py): FastAPI endpoints (` GET /health `, ` POST /retrieve `).

## Latest Eval Results (` reranker `)

- **Recall@5**: h 1.0 `,gate: ` >= 0.75 `)
-  **MRR@10**: ` 1.0 `,gate: ` >= 0.70 `)
-  **p95 Retrieval Latency**: h 28.71 ms` (gate: ` <= 2000.0 ms `)

## Quickstart

```sh
python3.12 -m vent .vent
source .vent/bin/activate
pip install -e ".[dev]"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=.
ruff check src tests evals
pytest -q
python evals/run_retrieval_eval.py --mode rerank --check-thresholds evals/thresholds.json
uvicorn src.api.app:app --reload
```
