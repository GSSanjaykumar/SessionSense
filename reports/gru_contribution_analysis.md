# SessionSense - GRU4Rec Contribution Analysis

## Evaluation configuration

- Test examples: 48,621
- Candidate depth: 100
- KNN weight: 1.0
- GRU weight: 0.75
- RRF constant: 60
- Final recommendation count: 20

## Recommendation contribution

- Examples with at least one GRU-only recommendation: 0

- GRU-only recommendation example rate: 0.00%

- Total GRU-only recommendations in final top 20: 0

- Average GRU-only recommendations per example: 0.0000

- Examples with any GRU candidate in final top 20: 39,672

- Shared recommendations across both candidate lists: 340,471

## Next-item prediction success

- Item-KNN hits@20: 12,980
- GRU4Rec hits@20: 8,528
- Hybrid hits@20: 14,272

- Both standalone models succeeded: 6,758

- KNN-only successes: 6,222

- GRU-only successes: 1,770

- Neither standalone model succeeded: 33,871

## Hybrid rescue analysis

- Examples where hybrid succeeded but KNN top 20 failed: 1,853

- Hybrid rescue rate: 3.81%

- KNN successes not retained by hybrid: 561

## Interpretation

A GRU-only recommendation is an item present in the GRU candidate list but absent from the Item-KNN candidate list, which appears in the final hybrid top 20.

Shared recommendations are present in both candidate lists. They receive contributions from both models in RRF fusion.

A hybrid rescue is a test example where the hybrid ranks the correct next item in its top 20, while standalone Item-KNN does not.

These measurements describe the frozen test evaluation. They were not used to tune the model.
