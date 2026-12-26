# Model Comparison — Validation

Eligible test examples: 48,621

| model | recall@5 | recall@10 | recall@20 | mrr@20 | ndcg@20 | target_coverage | recommendation_catalogue_coverage_top20 | reported_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.0034 | 0.0061 | 0.0101 | 0.0024 | 0.0040 | — | — | 0.0041 |
| Item-KNN | 0.1501 | 0.2068 | 0.2670 | 0.0989 | 0.1363 | 0.8630 | — | 0.1770 |
| GRU4Rec | 0.1117 | 0.1429 | 0.1754 | 0.0771 | 0.0992 | — | 0.1951 | 0.1218 |
| SASRec | 0.0495 | 0.0651 | 0.0817 | 0.0344 | 0.0450 | — | 0.1706 | 0.1061 |

## Evaluation notes

- All models use the same 48,789 eligible test examples.
- Target coverage measures how many evaluation targets are known to the training vocabulary.
- Recommendation catalogue coverage measures the fraction of catalogue items appearing in the top-20 recommendations.
- These two coverage measures are different and must not be compared as if they were the same metric.
- Latency measurement methods differ between the baseline/KNN evaluators and the neural-model evaluators. Treat latency values as preliminary, not as a fair speed ranking.

## Model ranking by Recall@20

1. **Item-KNN** — Recall@20: 0.2670
2. **GRU4Rec** — Recall@20: 0.1754
3. **SASRec** — Recall@20: 0.0817
4. **Popularity** — Recall@20: 0.0101