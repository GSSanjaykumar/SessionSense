# SessionSense
## Intelligent Next-Item Recommendation Engine

### 1. Project Overview

SessionSense is a session-based recommendation system that predicts items a user may interact with next, based on their current browsing session.

The project investigates multiple recommendation approaches:

- Popularity-based recommendation
- Item-KNN collaborative recommendation
- GRU4Rec sequential recommendation
- SASRec self-attention sequential recommendation
- A hybrid Item-KNN + GRU4Rec model using Reciprocal Rank Fusion (RRF)

The final system combines Item-KNN and GRU4Rec to improve recommendation quality over either standalone model.

---

### 2. Dataset

**Dataset:** RetailRocket recommender system dataset.

| Attribute | Value |
|---|---:|
| Total events | 2,756,101 |
| Unique visitors | 1,407,580 |
| Unique items | 235,061 |
| View events | 96.67% |
| Add-to-cart events | 2.52% |
| Transaction events | 0.81% |

The dataset contains user interaction events, including item views, add-to-cart actions, and transactions.

Sessions were constructed using a 30-minute inactivity threshold.

#### Session statistics

| Attribute | Count |
|---|---:|
| Total sessions | 1,761,675 |
| Multi-event sessions | 382,780 |
| Single-event sessions | 1,378,895 |

The data was divided chronologically into training, validation, and test sessions.

| Split | Sessions |
|---|---:|
| Training | 306,224 |
| Validation | 38,278 |
| Test | 38,278 |

The item vocabulary was constructed using training data only.

- Vocabulary size including PAD and UNK: 120,547
- PAD token index: 0
- UNK token index: 1
- Maximum sequence length used by neural models: 50

The evaluation dataset contains only eligible next-item targets that are known to the training vocabulary and are not already present in the interaction history.

---

### 3. Recommendation Approaches

#### 3.1 Popularity Baseline

The popularity model recommends items based on their interaction frequency in the training data.

It serves as a simple baseline to determine whether more advanced recommendation algorithms provide meaningful improvements.

#### 3.2 Item-KNN

Item-KNN uses item co-occurrence patterns from training sessions.

The implementation:

- Builds item co-occurrence statistics from training sessions.
- Uses unique items within each session.
- Considers the last 30 unique items when constructing co-occurrence pairs.
- Calculates similarity using a normalized co-occurrence score.
- Generates recommendations using the last 10 unique items in the current history.
- Excludes previously viewed items.
- Uses popular items as a fallback when necessary.

Item-KNN was the strongest standalone model in the experiments.

#### 3.3 GRU4Rec

GRU4Rec learns sequential interaction patterns using a Gated Recurrent Unit network.

Architecture:

- Item embedding dimension: 64
- GRU hidden dimension: 64
- One GRU layer
- Linear output layer over the item vocabulary

The model receives a sequence of previous interactions and produces scores for candidate next items.

#### 3.4 SASRec

SASRec uses self-attention to learn relationships between items in an interaction sequence.

The implemented architecture includes:

- Embedding dimension: 64
- Two attention heads
- One multi-head self-attention layer
- Causal attention masking
- Padding masking
- Residual connections and layer normalization
- Feed-forward network: 64 â†’ 128 â†’ 64

SASRec was evaluated as an additional sequential recommendation approach.

---

### 4. Evaluation Methodology

The evaluation uses next-item prediction.

For an eligible interaction prefix, the model generates a ranked list of recommendations. The actual next item is compared against that list.

The main ranking metrics are:

**Recall@K**

Measures whether the actual next item appears among the top K recommendations.

**MRR@K â€” Mean Reciprocal Rank**

Rewards models that place the correct next item higher in the recommendation list.

**NDCG@K â€” Normalized Discounted Cumulative Gain**

Measures ranking quality while giving greater importance to relevant items appearing near the top.

The principal evaluation cutoffs are K = 5, 10, and 20.

The final standalone test comparison uses 48,621 eligible test examples.

---

### 5. Standalone Model Results

The following results were obtained on the test split.

| Model | Recall@5 | Recall@10 | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.0034 | 0.0061 | 0.0101 | 0.0024 | 0.0040 |
| Item-KNN | 0.1501 | 0.2068 | 0.2670 | 0.0989 | 0.1363 |
| GRU4Rec | 0.1117 | 0.1429 | 0.1754 | 0.0771 | 0.0992 |
| SASRec | 0.0495 | 0.0651 | 0.0817 | 0.0344 | 0.0450 |

Item-KNN achieved the strongest standalone recommendation performance.

GRU4Rec captured useful sequential patterns but did not outperform Item-KNN independently.

SASRec was also evaluated, but its performance was lower in this experimental configuration.

---

### 6. Error and Model Disagreement Analysis

Item-KNN error analysis showed that recommendation performance varied with session history length and target item popularity.

#### Recall@20 by history length

| History length | Examples | Recall@20 |
|---|---:|---:|
| 1 | 21,047 | 0.3089 |
| 2â€“3 | 12,493 | 0.2911 |
| 4â€“5 | 4,877 | 0.2573 |
| 6â€“10 | 4,554 | 0.2077 |
| 11+ | 5,650 | 0.1133 |

The model performed better on shorter histories in this evaluation.

#### Recall@20 by target popularity

| Target training frequency | Examples | Recall@20 |
|---|---:|---:|
| 1 | 3,277 | 0.0915 |
| 2â€“5 | 8,072 | 0.1746 |
| 6â€“20 | 15,036 | 0.2362 |
| 21â€“100 | 17,253 | 0.3253 |
| 101+ | 4,983 | 0.4228 |

The model performed better on more frequently observed target items.

Model disagreement analysis also showed that the three recommendation approaches made different predictions. This supported investigating a hybrid approach rather than relying on a single model.

These analyses are descriptive. Test-set observations were not used to tune the final hybrid configuration.

---

### 7. Hybrid Recommendation Model

The final hybrid combines Item-KNN and GRU4Rec using Reciprocal Rank Fusion.

#### Why a hybrid?

Item-KNN provides strong item-to-item collaborative signals, while GRU4Rec learns sequential patterns.

Combining their rankings allows the system to use complementary recommendation signals.

#### Frozen configuration

| Parameter | Value |
|---|---:|
| Item-KNN candidate depth | 100 |
| GRU4Rec candidate depth | 100 |
| Item-KNN weight | 1.00 |
| GRU4Rec weight | 0.75 |
| RRF constant | 60 |
| Final recommendation count | 20 |

For a candidate item, the fusion score is:

RRF(item) = 1.00 / (60 + KNN rank) + 0.75 / (60 + GRU rank)

A model that does not recommend an item contributes no score for that item.

Candidates are sorted by their combined score, and the top 20 items form the final recommendation list.

---

### 8. Hybrid Validation Results

The hybrid configuration was selected using validation data.

Validation examples: 48,789.

| Model | Recall@5 | Recall@10 | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|
| Item-KNN | 0.1646 | 0.2236 | 0.2905 | 0.1090 | 0.1493 |
| GRU4Rec | 0.1230 | 0.1562 | 0.1907 | 0.0843 | 0.1082 |
| Hybrid RRF | 0.1924 | 0.2546 | 0.3215 | 0.1284 | 0.1716 |

The selected configuration achieved a 10.68% relative improvement in Recall@20 over Item-KNN on validation data.

The selected configuration was then frozen before test evaluation.

---

### 9. Final Hybrid Test Results

The frozen configuration was evaluated on 48,621 eligible test examples.

| Model | Recall@5 | Recall@10 | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|---:|---:|
| Item-KNN | 0.1501 | 0.2068 | 0.2670 | 0.0989 | 0.1363 |
| GRU4Rec | 0.1117 | 0.1429 | 0.1754 | 0.0771 | 0.0992 |
| Hybrid RRF | **0.1759** | **0.2350** | **0.2935** | **0.1172** | **0.1567** |

#### Relative improvement over Item-KNN

| Metric | Improvement |
|---|---:|
| Recall@5 | +17.18% |
| Recall@10 | +13.63% |
| Recall@20 | +9.95% |
| MRR@20 | +18.47% |
| NDCG@20 | +14.98% |

The hybrid outperformed both standalone models on all five reported ranking metrics.

The validation improvement was +10.68% in Recall@20, while the final test improvement was +9.95%.

This provides encouraging evidence that the hybrid improvement generalizes to the held-out test set.

The test set was not used to select or tune the hybrid configuration.

---

### 10. Hybrid Evaluation Timing

The frozen hybrid test evaluation processed 48,621 examples.

| Operation | Time |
|---|---:|
| Item-KNN candidate generation | 14.581 seconds |
| GRU4Rec candidate generation | 14.521 seconds |
| RRF fusion | 4.502 seconds |
| Hybrid pipeline | 33.604 seconds |
| Complete evaluation | 41.87 seconds |

The evaluation was executed using CUDA on an NVIDIA GeForce GTX 1650.

These timings represent the offline evaluation pipeline. They should not be interpreted as production API latency or concurrent serving throughput.

A separate production-style inference benchmark is required before making deployment latency claims.

---

### 11. Key Findings

1. Item-KNN was the strongest standalone model in the experiments.
2. GRU4Rec learned complementary sequential patterns despite lower standalone accuracy.
3. SASRec did not outperform the other approaches in the implemented configuration.
4. Error analysis showed that longer histories and less frequent target items were more difficult for Item-KNN.
5. The hybrid model improved all five ranking metrics over Item-KNN on the held-out test set.
6. The hybrid achieved a 9.95% relative improvement in Recall@20 over the strongest standalone baseline.
7. The validation-selected configuration retained its improvement on the test split.

---

### 12. Limitations and Future Work

The current experiments have several limitations:

- The dataset is based on historical RetailRocket interactions.
- Evaluation focuses on eligible known-vocabulary next-item targets.
- New or unseen items are not directly recommended by the current item vocabulary.
- The neural models use a maximum input sequence length of 50.
- Model quality may vary with dataset characteristics and interaction distributions.
- Offline evaluation does not establish real-world user satisfaction or business impact.
- The current timing results do not establish production serving performance.

Potential future improvements include:

- FastAPI-based recommendation serving.
- A demonstration interface for browsing histories and recommendations.
- Production-style latency and throughput testing.
- Cold-start handling for new users and items.
- More advanced candidate generation and reranking.
- Evaluation using online user feedback or an appropriate simulation.

---

### 13. Conclusion

SessionSense explores multiple approaches to session-based next-item recommendation using the RetailRocket dataset.

The project compares popularity-based recommendation, item-based collaborative filtering, recurrent neural networks, and self-attention-based sequential recommendation.

The final hybrid model combines Item-KNN and GRU4Rec through Reciprocal Rank Fusion.

On 48,621 eligible held-out test examples, the hybrid achieved Recall@20 of 0.2935, compared with 0.2670 for Item-KNN.

This represents a 9.95% relative improvement over the strongest standalone baseline, alongside improvements in Recall@5, Recall@10, MRR@20, and NDCG@20.

The results demonstrate the value of combining collaborative item relationships with learned sequential patterns in a session-based recommendation system.

---

### 14. Reproducibility and Project Artifacts

Important project artifacts include:

**Dataset and preprocessing**
- `data/processed/sessions_split.csv`
- `data/processed/item_vocab.json`

**Trained models**
- `models/item_knn.pkl`
- `models/gru4rec_best.pth`
- `models/sasrec_best.pth`

**Evaluation reports**
- `reports/model_comparison_test.md`
- `reports/inference_benchmark.md`
- `reports/item_knn_error_analysis.md`
- `reports/model_disagreement_analysis.md`
- `reports/hybrid_validation_report.md`
- `reports/hybrid_test_report.md`

**Hybrid evaluation scripts**
- `src/evaluation/evaluate_hybrid_validation.py`
- `src/evaluation/evaluate_hybrid_test.py`

The final hybrid configuration is the validation-selected configuration evaluated without further tuning on the test split.
