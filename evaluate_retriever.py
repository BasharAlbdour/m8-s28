from __future__ import annotations

import json
import os
import time

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer

from retrieval_helpers import CLASS_NAME, hybrid_search, index_corpus_if_needed
from rerank import cross_encoder_rerank

WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.jsonl")
EVAL_PATH = os.path.join(os.path.dirname(__file__), "data", "retrieval_eval.jsonl")


def evaluate_retriever(client, embedder, rows):
    """Evaluate hybrid baseline: recall@5, MRR, avg latency."""
    recall, mrr, latencies = 0, 0.0, []
    for row in rows:
        t0 = time.perf_counter()
        top = hybrid_search(client, row["query"], 5, embedder, alpha=0.5)
        latencies.append((time.perf_counter() - t0) * 1000)
        if row["gold_doc_id"] in top:
            recall += 1
            mrr += 1 / (top.index(row["gold_doc_id"]) + 1)
    n = len(rows)
    return {
        "recall@5": recall / n,
        "mrr": mrr / n,
        "avg_latency_ms": float(np.mean(latencies)),
    }


def evaluate_reranker(client, embedder, rows):
    """Evaluate two-stage rerank pipeline: recall@5, MRR, per-stage latency."""
    recall, mrr = 0, 0.0
    lat_hybrid, lat_rerank, lat_total = [], [], []

    for row in rows:
        q = row["query"]

        # Stage 1: hybrid retrieval + batch text resolution
        t0 = time.perf_counter()
        candidate_ids = hybrid_search(client, q, 50, embedder, alpha=0.5)
        res = (
            client.query.get(CLASS_NAME, ["doc_id", "text"])
            .with_where({
                "path": ["doc_id"],
                "operator": "ContainsAny",
                "valueTextArray": candidate_ids,
            })
            .with_limit(len(candidate_ids))
            .do()
        )
        items = res.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
        id_to_text = {it["doc_id"]: it["text"] for it in items}
        candidates = [
            {"doc_id": did, "text": id_to_text[did]}
            for did in candidate_ids
            if did in id_to_text
        ]
        t1 = time.perf_counter()

        # Stage 2: cross-encoder re-rank
        t2 = time.perf_counter()
        top = cross_encoder_rerank(q, candidates, k_out=5)
        t3 = time.perf_counter()

        lat_hybrid.append((t1 - t0) * 1000)
        lat_rerank.append((t3 - t2) * 1000)
        lat_total.append((t3 - t0) * 1000)

        if row["gold_doc_id"] in top:
            recall += 1
            mrr += 1 / (top.index(row["gold_doc_id"]) + 1)

    n = len(rows)
    return {
        "recall@5": recall / n,
        "mrr": mrr / n,
        "avg_hybrid_ms": float(np.mean(lat_hybrid)),
        "avg_rerank_ms": float(np.mean(lat_rerank)),
        "avg_total_ms": float(np.mean(lat_total)),
    }


def main():
    client = weaviate.Client(WEAVIATE_URL)
    if not client.is_ready():
        raise SystemExit(f"Weaviate not reachable at {WEAVIATE_URL}")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index_corpus_if_needed(client, CORPUS_PATH, embedder)

    with open(EVAL_PATH, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    print(f"Loaded {len(rows)} eval pairs.\n")

    print("Running hybrid baseline...")
    h = evaluate_retriever(client, embedder, rows)

    print("Running rerank pipeline...")
    r = evaluate_reranker(client, embedder, rows)

    print(f"\n{'='*55}")
    print(f"{'Metric':<30} {'Hybrid':>10} {'Rerank':>10}")
    print(f"{'='*55}")
    print(f"{'recall@5':<30} {h['recall@5']:>10.3f} {r['recall@5']:>10.3f}")
    print(f"{'MRR':<30} {h['mrr']:>10.3f} {r['mrr']:>10.3f}")
    print(f"{'avg latency (ms)':<30} {h['avg_latency_ms']:>10.1f} {r['avg_total_ms']:>10.1f}")
    print(f"{'='*55}")
    print(f"\nRerank pipeline breakdown (avg ms):")
    print(f"  hybrid retrieval : {r['avg_hybrid_ms']:6.1f} ms")
    print(f"  cross-encoder re-rank : {r['avg_rerank_ms']:6.1f} ms")
    print(f"  total            : {r['avg_total_ms']:6.1f} ms")
    print(f"  overhead         : {r['avg_total_ms'] - h['avg_latency_ms']:6.1f} ms")
    print(f"\nn = {len(rows)} queries")


if __name__ == "__main__":
    main()