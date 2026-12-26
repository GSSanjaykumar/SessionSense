# Model Comparison - Validation

Eligible validation examples: 48,789

| model | recall@5 | recall@10 | recall@20 | mrr@20 | ndcg@20 | target_coverage | recommendation_catalogue_coverage_top20 | reported_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.0039 | 0.0065 | 0.0108 | 0.0022 | 0.0040 | - | - | 0.0051 |
| Item-KNN | 0.1646 | 0.2236 | 0.2905 | 0.1090 | 0.1493 | 0.9064 | - | 0.1870 |
| GRU4Rec | 0.1230 | 0.1562 | 0.1907 | 0.0843 | 0.1082 | - | 0.1957 | 0.1204 |
| SASRec | 0.0548 | 0.0697 | 0.0877 | 0.0377 | 0.0489 | - | 0.1723 | 0.1090 |

## Evaluation notes

- All models use the same 48,789 eligible validation examples.
- Target coverage measures how many evaluation targets are known to the training vocabulary.
- Recommendation catalogue coverage measures the fraction of catalogue items appearing in the top-20 recommendations.
- These two coverage measures are different and must not be compared as if they were the same metric.
- Latency measurement methods differ between the baseline/KNN evaluators and the neural-model evaluators. Treat latency values as preliminary, not as a fair speed ranking.

## Model ranking by Recall@20

1. **Item-KNN** - Recall@20: 0.2905
2. **GRU4Rec** - Recall@20: 0.1907
3. **SASRec** - Recall@20: 0.0877
4. **Popularity** - Recall@20: 0.0108
