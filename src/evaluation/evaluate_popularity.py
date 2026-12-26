
import pandas as pd
from pathlib import Path
from collections import Counter

from src.models.popularity import PopularityRecommender


# -----------------------------------------
# 1. Load split data
# -----------------------------------------

DATA_PATH = Path("data/processed/sessions_split.csv")

df = pd.read_csv(DATA_PATH)

train = df[df["split"] == "train"]
validation = df[df["split"] == "validation"]
test = df[df["split"] == "test"]


def parse_sequences(data):
    return [
        list(map(int, sequence.split()))
        for sequence in data["item_sequence"]
    ]


train_sequences = parse_sequences(train)


# -----------------------------------------
# 2. Train popularity model
# -----------------------------------------

print("Training popularity recommender...")

model = PopularityRecommender()
model.fit(train_sequences)

print("Unique training items:", len(model.ranked_items))

print("\nTop 10 popular items:")

for item_id in model.recommend(10):
    print(
        f"Item {item_id}: "
        f"{model.item_counts[item_id]:,} interactions"
    )


# -----------------------------------------
# 3. Evaluate next-item predictions
# -----------------------------------------

def evaluate(data, split_name):

    sequences = parse_sequences(data)

    total_targets = 0
    known_targets = 0

    hits = Counter()
    reciprocal_ranks = Counter()
    ndcg_scores = Counter()

    k_values = [5, 10, 20]

    for sequence in sequences:

        # Every event after the first is a target.
        for target in sequence[1:]:

            total_targets += 1

            # The model cannot recommend unseen products.
            if target not in model.item_ranks:
                continue

            known_targets += 1

            rank = model.item_ranks[target]

            for k in k_values:

                if rank <= k:
                    hits[k] += 1

                    reciprocal_ranks[k] += 1 / rank

                    ndcg_scores[k] += 1 / (
                        __import__("math").log2(rank + 1)
                    )

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} EVALUATION")
    print("=" * 60)

    coverage = known_targets / total_targets if total_targets else 0

    print(f"Total next-item targets: {total_targets:,}")
    print(f"Known targets: {known_targets:,}")
    print(f"Unseen targets: {total_targets - known_targets:,}")
    print(f"Target coverage: {coverage:.4f}")

    if known_targets == 0:
        return

    print("\nRanking metrics (known targets):")

    for k in k_values:

        recall = hits[k] / known_targets
        mrr = reciprocal_ranks[k] / known_targets
        ndcg = ndcg_scores[k] / known_targets

        print(f"\n@{k}")
        print(f"Recall: {recall:.4f}")
        print(f"MRR:    {mrr:.4f}")
        print(f"NDCG:   {ndcg:.4f}")


# -----------------------------------------
# 4. Evaluate validation and test
# -----------------------------------------

evaluate(validation, "validation")
evaluate(test, "test")


# -----------------------------------------
# 5. Save recommendation ranking
# -----------------------------------------

output = pd.DataFrame({
    "itemid": model.ranked_items[:100],
    "interaction_count": [
        model.item_counts[item]
        for item in model.ranked_items[:100]
    ]
})

output.to_csv(
    "data/processed/popularity_top100.csv",
    index=False
)

print("\nSaved popularity ranking.")
print("Popularity baseline completed.")
