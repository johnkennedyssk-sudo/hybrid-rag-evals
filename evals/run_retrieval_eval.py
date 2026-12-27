import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.ingest.chunker import load_and_chunk_dir
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker


def load_eval_set(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid", "rerank"], default="rerank")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/sample_docs"))
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl"))
    parser.add_argument("--check-thresholds", type=Path, default=None)
    args = parser.parse_args()

    chunks = load_and_chunk_dir(args.docs_dir)
    eval_rows = load_eval_set(args.eval_set)
    answerable_rows = [r for r in eval_rows if r.get("answerable", True)]

    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, device="cpu")
    reranker = CrossEncoderReranker(device="cpu") if args.mode == "rerank" else None

    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    for row in answerable_rows:
        query = row["query"]
        expected = set(row["expected_doc_ids"])

        t0 = time.perf_counter()
        if args.mode == "bm25":
            results = bm25.search(query, top_k=10)
        elif args.mode == "dense":
            results = dense.search(query, top_k=10)
        elif args.mode == "hybrid":
            b_res = bm25.search(query, top_k=10)
            d_res = dense.search(query, top_k=10)
            results = reciprocal_rank_fusion([b_res, d_res], top_k=10)
        else:
            b_res = bm25.search(query, top_k=10)
            d_res = dense.search(query, top_k=10)
            fused = reciprocal_rank_fusion([b_res, d_res], top_k=10)
            assert reranker is not None
            results = reranker.rerank(query, fused, top_k=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        top5_docs = {r.chunk.doc_id for r in results[:5]}
        recalls.append(1.0 if expected & top5_docs else 0.0)

        rr = 0.0
        for rank, r in enumerate(results[:10], start=1):
            if r.chunk.doc_id in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    metrics = {
        "mode": args.mode,
        "recall_at_5": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "mrr_at_10": round(float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0, 4),
        "p95_retrieval_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
    }
    print(json.dumps(metrics, indent=2))

    if args.check_thresholds:
        thresholds = json.loads(args.check_thresholds.read_text(encoding="utf-8"))
        failures = []
        if metrics["recall_at_5"] < thresholds["recall_at_5"]:
            failures.append(f"recall_at_5 {metrics['recall_at_5']} < {thresholds['recall_at_5']}")
        if metrics["mrr_at_10"] < thresholds["mrr_at_10"]:
            failures.append(f"mrr_at_10 {metrics['mrr_at_10']} < {thresholds['mrr_at_10']}")
        if metrics["p95_retrieval_ms"] > thresholds["p95_retrieval_ms"]:
            failures.append(f"p95_retrieval_ms {metrics['p95_retrieval_ms']} > {thresholds['p95_retrieval_ms']}")

        if failures:
            print("THRESHOLD CHECK FAILED:", "; ".join(failures))
            return 1
        print("THRESHOLD CHECK PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
