# SessionSense - Frozen Hybrid Test Evaluation

## Frozen configuration

- Candidate depth: 100
- KNN weight: 1.0
- GRU weight: 0.75
- RRF constant: 60
- Final recommendations: 20
- Test examples: 48,621

## Test metrics

|   eligible_examples |   Recall@5 |     MRR@5 |    NDCG@5 |   Recall@10 |    MRR@10 |   NDCG@10 |   Recall@20 |    MRR@20 |   NDCG@20 | model                  |   candidate_depth |   knn_weight |   gru_weight |
|--------------------:|-----------:|----------:|----------:|------------:|----------:|----------:|------------:|----------:|----------:|:-----------------------|------------------:|-------------:|-------------:|
|               48621 |   0.1501   | 0.0871935 | 0.102771  |    0.206804 | 0.0947321 | 0.121077  |    0.266963 | 0.0988868 | 0.136261  | Item-KNN               |                20 |            1 |         0    |
|               48621 |   0.11168  | 0.0706766 | 0.0808645 |    0.142922 | 0.0748503 | 0.0909713 |    0.175397 | 0.0771106 | 0.0991907 | GRU4Rec                |                20 |            0 |         1    |
|               48621 |   0.175891 | 0.105121  | 0.12266   |    0.234981 | 0.113071  | 0.141833  |    0.293536 | 0.117154  | 0.15666   | Item-KNN + GRU4Rec RRF |               100 |            1 |         0.75 |

## Inference pipeline timing

|   test_examples |   knn_candidate_generation_seconds |   gru_candidate_generation_seconds |   rrf_fusion_seconds |   knn_ms_per_example |   gru_ms_per_example |   rrf_ms_per_example |   hybrid_pipeline_seconds |
|----------------:|-----------------------------------:|-----------------------------------:|---------------------:|---------------------:|---------------------:|---------------------:|--------------------------:|
|           48621 |                            13.4519 |                            11.5929 |              5.15427 |             0.276668 |             0.238434 |             0.106009 |                   30.1991 |

## Recall comparison

- Item-KNN Recall@20: 0.266963
- Hybrid Recall@20: 0.293536
- Relative change: +9.95%

## Methodology

The hybrid configuration was selected using validation data and frozen before this test evaluation.

No test-set tuning was performed.

The timing figures represent offline candidate-generation and fusion measurements on the local evaluation machine. They are not production API latency measurements.
