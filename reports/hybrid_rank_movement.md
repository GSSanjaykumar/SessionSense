# SessionSense - Hybrid Rank Movement Analysis

## Methodology

This analysis compares the frozen RRF ranking with the original Item-KNN candidate ranking.

A positive rank gain means an item moved upward. For example, moving from rank 15 to rank 7 gives a rank gain of +8.

Only shared items appearing in the final hybrid top 20 are included in the shared-item movement counts.

Target rank comparisons are calculated when the target has a rank in both the Item-KNN candidate list and the final hybrid top 20.

## Results

- test_examples: 48621
- shared_items_in_hybrid_top20: 340471
- shared_items_promoted: 280209
- shared_items_demoted: 31537
- shared_items_unchanged: 28725
- shared_item_promotion_rate: 0.823004
- average_shared_rank_gain: 25.909519
- targets_present_in_both_candidate_lists: 10531
- target_shared_candidate_rate: 0.216594
- targets_in_hybrid_top20: 14272
- targets_promoted_into_hybrid_top20: 1853
- targets_with_comparable_knn_and_hybrid_rank: 14272
- target_rank_improved: 6159
- target_rank_worsened: 4031
- target_rank_unchanged: 4082
- target_rank_improvement_rate: 0.431544
- average_target_rank_gain: 4.714616

## Interpretation

Positive rank gain indicates upward movement relative to Item-KNN. Negative rank gain indicates downward movement.

Target promotions count cases where the target was absent from the Item-KNN candidate list or ranked below 20, but entered the hybrid top 20.

The frozen model configuration was not changed.
