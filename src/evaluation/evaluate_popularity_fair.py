
import pandas as pd
import math
import time
from pathlib import Path
from collections import Counter
from src.models.popularity import PopularityRecommender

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

print("Training popularity model...")

model = PopularityRecommender()
model.fit(parse_sequences(train))

K_VALUES = [5, 10, 20]
results = []

def evaluate(data, split_name):

    total = 0
    known = 0
    unseen = 0
    repeated = 0
    eligible = 0

    hits = Counter()
    reciprocal_ranks = Counter()
    ndcg_scores = Counter()

    total_latency = 0.0

    for sequence in parse_sequences(data):

        for index in range(1, len(sequence)):

            total += 1

            history = sequence[:index]
            target = sequence[index]

            if target not in model.item_counts:
                unseen += 1
                continue

            known += 1

            if target in history:
                repeated += 1
                continue

            eligible += 1

            start = time.perf_counter()

            seen_items = set(history)
            recommendations = []

            for item in model.ranked_items:
                if item not in seen_items:
                    recommendations.append(item)

                    if len(recommendations) == max(K_VALUES):
                        break

            total_latency += time.perf_counter() - start

            try:
                rank = recommendations.index(target) + 1
            except ValueError:
                rank = None

            for k in K_VALUES:

                if rank is not None and rank <= k:
                    hits[k] += 1
                    reciprocal_ranks[k] += 1 / rank
                    ndcg_scores[k] += 1 / math.log2(rank + 1)

    print("\n" + "=" * 50)
    print(split_name.upper())
    print("=" * 50)

    print("Total targets:", total)
    print("Known targets:", known)
    print("Unseen targets:", unseen)
    print("Repeated targets:", repeated)
    print("Eligible targets:", eligible)

    row = {
        "split": split_name,
        "total_targets": total,
        "known_targets": known,
        "unseen_targets": unseen,
        "repeated_targets": repeated,
        "eligible_targets": eligible
    }

    for k in K_VALUES:

        recall = hits[k] / eligible if eligible else 0
        mrr = reciprocal_ranks[k] / eligible if eligible else 0
        ndcg = ndcg_scores[k] / eligible if eligible else 0

        print(f"\n@{k}")
        print(f"Recall: {recall:.4f}")
        print(f"MRR:    {mrr:.4f}")
        print(f"NDCG:   {ndcg:.4f}")

        row[f"recall@{k}"] = recall
        row[f"mrr@{k}"] = mrr
        row[f"ndcg@{k}"] = ndcg

    latency = (
        total_latency / eligible * 1000
        if eligible else 0
    )

    print(f"\nAverage latency: {latency:.4f} ms")

    row["avg_latency_ms"] = latency
    results.append(row)


evaluate(validation, "validation")
evaluate(test, "test")

output = Path("reports/popularity_fair_results.csv")
output.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(output, index=False)

print("\nSaved:", output)
print("Fair popularity evaluation completed.")
