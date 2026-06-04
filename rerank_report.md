# Rerank Report — Module 8 Thursday Stretch


## Setup

- Hybrid `k_in`: _50_
- Re-ranked `k_out`: _5_
- Cross-encoder model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Hardware (CPU model, RAM, OS): Intel CPU, 16 GB RAM, Windows 11 (CPU-only inference)

## Metrics Table

| Pipeline | recall@5 | MRR | Stage 1 latency (ms) | Stage 2 latency (ms) | Total latency (ms) |
|---|---|---|---|---|---|
| Hybrid (lab baseline) | 0.850 | 0.664 | 80.0 | — | 80.0 |
| Hybrid + cross-encoder rerank | 0.783 | 0.623 | 139.7 | 8,654.8 | 8,794.5 |

## When Does Re-Ranking Pay Off?

Per-query diagnosis across all 60 pairs showed: 45 queries correct by both
pipelines, 5 hybrid-only losses (all paraphrastic), 1 rerank-only win
(paraphrastic), 9 misses by both. Net result: recall dropped 0.850 → 0.783,
MRR dropped 0.664 → 0.623 — the reranker hurt more than it helped.

The results suggest a model-corpus mismatch.
 `cross-encoder/ms-marco-MiniLM-L-6-v2`
is trained on MS MARCO web search query-passage pairs, where the task is
"does this passage answer this query?" The corpus is Stack Exchange
CQADupStack posts, where the correct task is paraphrastic duplicate
detection. For *"Google Services hogging data - how to stop it?"*, hybrid
ranked gold document `android:26178` at position 2; the cross-encoder
demoted it to position 8, promoting `android:40763` and `android:16924`
— wrong answers that scored higher on the MS MARCO relevance function.
Re-ranking pays off when the cross-encoder's training distribution matches
the corpus domain and when the gold document is in the top-50 but not
top-5. A model trained for duplicate-question detection, such as cross-encoder/quora-distilroberta-base, may perform better on this dataset.

## Latency Overhead

The cross-encoder adds **8,654.8 ms per query** on CPU, scoring 50 pairs
sequentially. A standalone benchmark confirmed the model scores 50 short
pairs in ~227 ms; the higher measured latency reflects longer Stack Exchange
token sequences. The overhead is consistent across queries since the
cross-encoder always scores exactly `k_in=50` pairs — computation is fixed
at `O(k_in)` forward passes regardless of query difficulty. 

## At What Corpus Size or Query Volume Does It Stop Being Worth It?

Based on the measured latency of 8,794.5 ms per query, the reranking
pipeline achieves a maximum throughput of approximately 0.11 QPS (queries
per second), or fewer than 7 queries per minute. At this throughput, the
system is unsuitable for interactive applications, production search
systems, or any workload with moderate query volume.

Corpus size is not the primary bottleneck because the cross-encoder always
scores exactly `k_in=50` candidate documents regardless of whether the
corpus contains 1,200 or 1,200,000 documents. Hybrid retrieval remains
relatively efficient due to Weaviate's indexing structures, while the
cross-encoder dominates total query time.

Using the measured results, the practical cross-over point is well below
1 QPS on the tested CPU-only hardware. Any workload requiring near
real-time responses or sustained concurrent traffic would need a different
approach, such as a lighter reranker, aggressive caching of frequent
queries, reducing the candidate set size, or replacing the cross-encoder
with a more scalable retrieval architecture. In this experiment, the
reranking stage increased latency substantially while reducing retrieval
quality, making it difficult to justify at any meaningful query volume on
CPU with this model. A domain-matched cross-encoder and GPU inference may improve both latency and
retrieval quality, but evaluating those alternatives is outside the scope of
this experiment.