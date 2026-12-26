# SessionSense - Model Disagreement Analysis

Eligible test examples: 48,621

## Individual model performance

| Model | Hits@20 | Recall@20 |
|---|---:|---:|
| Item-KNN | 12,980 | 0.2670 |
| GRU4Rec | 8,528 | 0.1754 |
| SASRec | 3,972 | 0.0817 |

## Correct-prediction breakdown

| Category | Examples | Percentage |
|---|---:|---:|
| knn_only_correct | 6,057 | 12.46% |
| gru_only_correct | 1,494 | 3.07% |
| sasrec_only_correct | 260 | 0.53% |
| all_three_correct | 3,271 | 6.73% |
| none_correct | 33,611 | 69.13% |
| union_hit | 15,010 | 30.87% |

## Pairwise recommendation overlap

| Model pair | Mean overlap | Mean Jaccard |
|---|---:|---:|
| Item-KNN vs GRU4Rec | 2.39 | 0.0743 |
| Item-KNN vs SASRec | 0.99 | 0.0295 |
| GRU4Rec vs SASRec | 1.18 | 0.0353 |

## Evaluation protocol

- All models use identical eligible test prefixes.
- GRU4Rec and SASRec receive the latest 50 history items.
- All models exclude every previously seen item.
- Item-KNN uses its original recommendation implementation.
- Item-KNN IDs are mapped to vocabulary indices.
- PAD and UNK are excluded from neural predictions.
- The diagnostic union uses up to 60 candidates, not a top-20 hybrid.
- No model was retrained or modified.

## Interpretation

Unique correct predictions indicate complementary strengths between models.
A diagnostic union is not a production hybrid result. Any hybrid must be developed and selected on validation data.
