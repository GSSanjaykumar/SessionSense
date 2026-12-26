# SessionSense — Model Comparison

Dataset: RetailRocket
Evaluation: Chronological split
Eligible targets: Seen items excluded

| Model | Split | Recall@5 | Recall@10 | Recall@20 | MRR@20 | NDCG@20 |
|---|---|---:|---:|---:|---:|---:|
| Popularity | Validation | 0.0039 | 0.0065 | 0.0108 | 0.0022 | 0.0040 |
| Item-KNN | Validation | 0.1646 | 0.2236 | 0.2905 | 0.1090 | 0.1493 |
| Popularity | Test | 0.0034 | 0.0061 | 0.0101 | 0.0024 | 0.0040 |
| Item-KNN | Test | 0.1501 | 0.2068 | 0.2670 | 0.0989 | 0.1363 |

## Test latency

- Popularity: 0.0041 ms
- Item-KNN: 0.1770 ms

## Training details

- Training sessions: 306,224
- Training vocabulary: 120,545 items
- Item-KNN co-occurrence pairs: 1,261,937
- Item-KNN maximum session items for pair generation: 30