# SessionSense - Item-KNN Error Analysis

## Evaluation configuration

- Training sessions: 306,224
- Test sessions: 38,278
- Eligible test examples: 48,621
- Recommendation cutoff: 20
- Evaluation uses the complete eligible test set.

## Overall results

- Final Recall@20: 0.2670
- Neighbour-only Recall@20: 0.2663
- Fallback hit rate: 0.0006
- Neighbour recommendation share: 83.53%
- Popularity fallback share: 16.47%

## Performance by history length

| history_bucket   |   examples |   recall_at_20 |   neighbor_recall_at_20 |   fallback_hit_rate |   avg_fallback_recommendations |
|:-----------------|-----------:|---------------:|------------------------:|--------------------:|-------------------------------:|
| 1                |      21047 |       0.308928 |                0.307692 |         0.00123533  |                       6.21233  |
| 2-3              |      12493 |       0.291123 |                0.290723 |         0.000400224 |                       1.97655  |
| 4-5              |       4877 |       0.25733  |                0.25733  |         0           |                       0.562436 |
| 6-10             |       4554 |       0.207729 |                0.207729 |         0           |                       0.213    |
| 11+              |       5650 |       0.113274 |                0.113274 |         0           |                       0.179469 |

## Performance by target item popularity

| target_frequency_bucket   |   examples |   recall_at_20 |   neighbor_recall_at_20 |   fallback_hit_rate |   avg_target_frequency |
|:--------------------------|-----------:|---------------:|------------------------:|--------------------:|-----------------------:|
| 1                         |       3277 |      0.0915471 |               0.0915471 |          0          |                 1      |
| 2-5                       |       8072 |      0.174554  |               0.174554  |          0          |                 3.319  |
| 6-20                      |      15036 |      0.236167  |               0.236167  |          0          |                11.8609 |
| 21-100                    |      17253 |      0.325335  |               0.325335  |          0          |                46.2667 |
| 101+                      |       4983 |      0.422838  |               0.416616  |          0.00622115 |               202.459  |

## Fallback behaviour

|   test_examples |   total_recommendations |   neighbor_recommendations |   fallback_recommendations |   neighbor_share |   fallback_share |   neighbor_recall_at_20 |   final_recall_at_20 |   fallback_hit_rate |
|----------------:|------------------------:|---------------------------:|---------------------------:|-----------------:|-----------------:|------------------------:|---------------------:|--------------------:|
|           48621 |                  972420 |                     812249 |                     160171 |         0.835286 |         0.164714 |                0.266325 |             0.266963 |         0.000637585 |

## Failure analysis

- Missed recommendations: 35,641
- Failure rate: 73.30%

Failure examples are saved in `item_knn_failure_examples.csv`.

## Interpretation notes

- Neighbour-only recommendations are the initial top-K co-occurrence results.
- Fallback recommendations are items added by the model's popularity fallback.
- Target frequency is the number of training sessions containing the target item.
- Recall is measured at the next-item prediction level; each eligible prefix contributes one target.

The analysis is descriptive and does not establish causal relationships.