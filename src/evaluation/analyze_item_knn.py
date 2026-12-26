
import json
import heapq
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

from src.data.gru_dataset import SessionDataset


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/processed/sessions_split.csv")
VOCAB_PATH = Path("data/processed/item_vocab.json")
MODEL_PATH = Path("models/item_knn.pkl")

OUTPUT_DIR = Path("reports")

TOP_K = 20
MAX_LENGTH = 50


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("SESSIONSENSE - ITEM-KNN ERROR ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

with open(VOCAB_PATH, "r") as f:
    vocab = json.load(f)

item_to_idx = vocab["item_to_idx"]

train_sequences = [
    list(map(int, str(s).split()))
    for s in train_df["item_sequence"]
]

test_sequences = [
    list(map(int, str(s).split()))
    for s in test_df["item_sequence"]
]

# Canonical test examples, matching GRU4Rec eligibility.
test_dataset = SessionDataset(
    test_df["item_sequence"].tolist(),
    vocab,
    max_length=MAX_LENGTH
)

print("Training sessions:", len(train_sequences))
print("Test sessions:", len(test_sequences))
print("Eligible test examples:", len(test_dataset))


# ============================================================
# LOAD TRAINED ITEM-KNN
# ============================================================

print("\nLoading Item-KNN...")

model = joblib.load(MODEL_PATH)

print("Item-KNN loaded.")
print("Items with similarity neighbours:", len(model.similarity))
print("Popularity catalogue:", len(model.popular_items))


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_neighbor_recommendations(history, k=TOP_K):
    """
    Reproduce the neighbour-scoring and top-K selection
    performed by ItemKNNRecommender.recommend().
    """

    scores = Counter()
    seen_items = set(history)

    recent_items = list(dict.fromkeys(history))[-10:]

    for item in recent_items:

        neighbors = model.similarity.get(item, {})

        for candidate, similarity_score in neighbors.items():

            if candidate not in seen_items:
                scores[candidate] += similarity_score

    recommendations = heapq.nlargest(
        k,
        scores,
        key=lambda item: (scores[item], -item)
    )

    return recommendations


def get_history_bucket(length):

    if length == 1:
        return "1"

    if length <= 3:
        return "2-3"

    if length <= 5:
        return "4-5"

    if length <= 10:
        return "6-10"

    return "11+"


def get_frequency_bucket(count):

    if count <= 1:
        return "1"

    if count <= 5:
        return "2-5"

    if count <= 20:
        return "6-20"

    if count <= 100:
        return "21-100"

    return "101+"


# ============================================================
# EVALUATE EVERY ELIGIBLE TEST PREFIX
# ============================================================

print("\nEvaluating test examples...")

records = []

total_neighbor_recommendations = 0
total_final_recommendations = 0
total_fallback_recommendations = 0

for sample_number, (session_idx, position) in enumerate(
    test_dataset.samples, start=1
):

    sequence = test_sequences[session_idx]

    history = sequence[:position]
    target = sequence[position]

    # Direct neighbour recommendations before popularity fallback.
    neighbor_recs = get_neighbor_recommendations(history, TOP_K)

    # Final recommendations from the actual trained model.
    final_recs = model.recommend(history, k=TOP_K)

    neighbor_set = set(neighbor_recs)
    final_set = set(final_recs)

    # Fallback items are recommendations added after the
    # initial neighbour top-K selection.
    fallback_items = [
        item for item in final_recs
        if item not in neighbor_set
    ]

    neighbor_hit = int(target in neighbor_set)
    final_hit = int(target in final_set)
    fallback_hit = int(target in fallback_items)

    target_frequency = model.item_counts.get(target, 0)

    history_length = len(history)

    records.append({
        "session_index": session_idx,
        "position": position,
        "history_length": history_length,
        "history_bucket": get_history_bucket(history_length),
        "target_item": target,
        "target_frequency": target_frequency,
        "target_frequency_bucket": get_frequency_bucket(
            target_frequency
        ),
        "neighbor_recommendation_count": len(neighbor_recs),
        "fallback_recommendation_count": len(fallback_items),
        "neighbor_hit_at_20": neighbor_hit,
        "final_hit_at_20": final_hit,
        "fallback_hit_at_20": fallback_hit
    })

    total_neighbor_recommendations += len(neighbor_recs)
    total_final_recommendations += len(final_recs)
    total_fallback_recommendations += len(fallback_items)

    if sample_number % 10000 == 0:
        print(
            f"Processed {sample_number:,}/"
            f"{len(test_dataset):,} examples"
        )


# ============================================================
# BUILD ANALYSIS DATAFRAME
# ============================================================

results = pd.DataFrame(records)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(
    OUTPUT_DIR / "item_knn_error_analysis.csv",
    index=False
)


# ============================================================
# ANALYSIS 1: HISTORY LENGTH
# ============================================================

history_analysis = (
    results.groupby("history_bucket", observed=False)
    .agg(
        examples=("final_hit_at_20", "count"),
        recall_at_20=("final_hit_at_20", "mean"),
        neighbor_recall_at_20=("neighbor_hit_at_20", "mean"),
        fallback_hit_rate=("fallback_hit_at_20", "mean"),
        avg_fallback_recommendations=(
            "fallback_recommendation_count", "mean"
        )
    )
    .reset_index()
)

history_order = ["1", "2-3", "4-5", "6-10", "11+"]

history_analysis["history_bucket"] = pd.Categorical(
    history_analysis["history_bucket"],
    categories=history_order,
    ordered=True
)

history_analysis = history_analysis.sort_values("history_bucket")

history_analysis.to_csv(
    OUTPUT_DIR / "item_knn_history_analysis.csv",
    index=False
)


# ============================================================
# ANALYSIS 2: TARGET ITEM POPULARITY
# ============================================================

popularity_analysis = (
    results.groupby("target_frequency_bucket", observed=False)
    .agg(
        examples=("final_hit_at_20", "count"),
        recall_at_20=("final_hit_at_20", "mean"),
        neighbor_recall_at_20=("neighbor_hit_at_20", "mean"),
        fallback_hit_rate=("fallback_hit_at_20", "mean"),
        avg_target_frequency=("target_frequency", "mean")
    )
    .reset_index()
)

popularity_order = ["1", "2-5", "6-20", "21-100", "101+"]

popularity_analysis["target_frequency_bucket"] = pd.Categorical(
    popularity_analysis["target_frequency_bucket"],
    categories=popularity_order,
    ordered=True
)

popularity_analysis = popularity_analysis.sort_values(
    "target_frequency_bucket"
)

popularity_analysis.to_csv(
    OUTPUT_DIR / "item_knn_popularity_analysis.csv",
    index=False
)


# ============================================================
# ANALYSIS 3: FALLBACK BEHAVIOUR
# ============================================================

total_recommendations = total_final_recommendations

fallback_share = (
    total_fallback_recommendations / total_recommendations
    if total_recommendations else 0
)

neighbor_share = (
    total_neighbor_recommendations / total_recommendations
    if total_recommendations else 0
)

fallback_summary = pd.DataFrame([{
    "test_examples": len(results),
    "total_recommendations": total_recommendations,
    "neighbor_recommendations": total_neighbor_recommendations,
    "fallback_recommendations": total_fallback_recommendations,
    "neighbor_share": neighbor_share,
    "fallback_share": fallback_share,
    "neighbor_recall_at_20": results["neighbor_hit_at_20"].mean(),
    "final_recall_at_20": results["final_hit_at_20"].mean(),
    "fallback_hit_rate": results["fallback_hit_at_20"].mean()
}])

fallback_summary.to_csv(
    OUTPUT_DIR / "item_knn_fallback_analysis.csv",
    index=False
)


# ============================================================
# ANALYSIS 4: MODEL FAILURE EXAMPLES
# ============================================================

failures = results[
    results["final_hit_at_20"] == 0
].copy()

failures = failures.sort_values(
    ["history_length", "target_frequency"],
    ascending=[False, True]
)

failures.to_csv(
    OUTPUT_DIR / "item_knn_failure_examples.csv",
    index=False
)


# ============================================================
# SUMMARY REPORT
# ============================================================

overall_recall = results["final_hit_at_20"].mean()
neighbor_recall = results["neighbor_hit_at_20"].mean()

report = []

report.append("# SessionSense - Item-KNN Error Analysis")
report.append("")
report.append("## Evaluation configuration")
report.append("")
report.append(f"- Training sessions: {len(train_sequences):,}")
report.append(f"- Test sessions: {len(test_sequences):,}")
report.append(f"- Eligible test examples: {len(results):,}")
report.append(f"- Recommendation cutoff: {TOP_K}")
report.append("- Evaluation uses the complete eligible test set.")
report.append("")
report.append("## Overall results")
report.append("")
report.append(f"- Final Recall@20: {overall_recall:.4f}")
report.append(f"- Neighbour-only Recall@20: {neighbor_recall:.4f}")
report.append(f"- Fallback hit rate: {results['fallback_hit_at_20'].mean():.4f}")
report.append(f"- Neighbour recommendation share: {neighbor_share:.2%}")
report.append(f"- Popularity fallback share: {fallback_share:.2%}")
report.append("")
report.append("## Performance by history length")
report.append("")
report.append(history_analysis.to_markdown(index=False))
report.append("")
report.append("## Performance by target item popularity")
report.append("")
report.append(popularity_analysis.to_markdown(index=False))
report.append("")
report.append("## Fallback behaviour")
report.append("")
report.append(fallback_summary.to_markdown(index=False))
report.append("")
report.append("## Failure analysis")
report.append("")
report.append(f"- Missed recommendations: {len(failures):,}")
report.append(
    f"- Failure rate: {len(failures) / len(results):.2%}"
)
report.append("")
report.append(
    "Failure examples are saved in "
    "`item_knn_failure_examples.csv`."
)
report.append("")
report.append("## Interpretation notes")
report.append("")
report.append(
    "- Neighbour-only recommendations are the initial top-K "
    "co-occurrence results."
)
report.append(
    "- Fallback recommendations are items added by the model's "
    "popularity fallback."
)
report.append(
    "- Target frequency is the number of training sessions "
    "containing the target item."
)
report.append(
    "- Recall is measured at the next-item prediction level; "
    "each eligible prefix contributes one target."
)
report.append("")
report.append(
    "The analysis is descriptive and does not establish "
    "causal relationships."
)

(OUTPUT_DIR / "item_knn_error_analysis.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("ITEM-KNN ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"Eligible examples: {len(results):,}")
print(f"Overall Recall@20: {overall_recall:.4f}")
print(f"Neighbour-only Recall@20: {neighbor_recall:.4f}")
print(f"Fallback recommendation share: {fallback_share:.2%}")
print(f"Failure rate: {len(failures) / len(results):.2%}")

print("\nHistory length analysis:")
print(history_analysis.to_string(index=False))

print("\nTarget popularity analysis:")
print(popularity_analysis.to_string(index=False))

print("\nFallback summary:")
print(fallback_summary.to_string(index=False))

print("\nReports saved in:", OUTPUT_DIR)
