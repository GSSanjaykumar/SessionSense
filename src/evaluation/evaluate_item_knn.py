
import pandas as pd
import joblib
import math
import time
from pathlib import Path
from collections import Counter

DATA_PATH = Path("data/processed/sessions_split.csv")
MODEL_PATH = Path("models/item_knn.pkl")

print("Loading Item-KNN model...")
model = joblib.load(MODEL_PATH)

print("Loading session data...")
df = pd.read_csv(DATA_PATH)

K_VALUES = [5, 10, 20]
MAX_K = max(K_VALUES)

results = []


def evaluate(data, split_name):

    total_targets = 0
    known_targets = 0
    unseen_targets = 0
    repeated_targets = 0
    eligible_targets = 0

    hits = Counter()
    reciprocal_ranks = Counter()
    ndcg_scores = Counter()

    total_latency = 0.0

    print(f"\nEvaluating {split_name}...")

    for sequence_string in data["item_sequence"]:

        sequence = list(map(int, sequence_string.split()))

        for index in range(1, len(sequence)):

            total_targets += 1

            history = sequence[:index]
            target = sequence[index]

            # Target must exist in the training vocabulary.
            if target not in model.item_counts:
                unseen_targets += 1
                continue

            known_targets += 1

            # Previously seen targets cannot be recommended.
            if target in history:
                repeated_targets += 1
                continue

            eligible_targets += 1

            start = time.perf_counter()

            recommendations = model.recommend(
                history,
                k=MAX_K
            )

            total_latency += time.perf_counter() - start

            # Find the target's ranking position.
            try:
                rank = recommendations.index(target) + 1
            except ValueError:
                rank = None

            for k in K_VALUES:

                if rank is not None and rank <= k:

                    hits[k] += 1
                    reciprocal_ranks[k] += 1 / rank
                    ndcg_scores[k] += 1 / math.log2(rank + 1)

    coverage = known_targets / total_targets if total_targets else 0
    eligible_ratio = eligible_targets / total_targets if total_targets else 0

    print("\n" + "=" * 55)
    print(f"{split_name.upper()} RESULTS")
    print("=" * 55)

    print(f"Total targets:       {total_targets:,}")
    print(f"Known targets:       {known_targets:,}")
    print(f"Unseen targets:      {unseen_targets:,}")
    print(f"Repeated targets:    {repeated_targets:,}")
    print(f"Eligible targets:    {eligible_targets:,}")
    print(f"Vocabulary coverage: {coverage:.4f}")
    print(f"Eligible ratio:      {eligible_ratio:.4f}")

    print("\nRanking metrics:")

    row = {
        "split": split_name,
        "total_targets": total_targets,
        "known_targets": known_targets,
        "unseen_targets": unseen_targets,
        "repeated_targets": repeated_targets,
        "eligible_targets": eligible_targets,
        "target_coverage": coverage,
        "eligible_ratio": eligible_ratio
    }

    if eligible_targets:

        for k in K_VALUES:

            recall = hits[k] / eligible_targets
            mrr = reciprocal_ranks[k] / eligible_targets
            ndcg = ndcg_scores[k] / eligible_targets

            print(f"\n@{k}")
            print(f"Recall: {recall:.4f}")
            print(f"MRR:    {mrr:.4f}")
            print(f"NDCG:   {ndcg:.4f}")

            row[f"recall@{k}"] = recall
            row[f"mrr@{k}"] = mrr
            row[f"ndcg@{k}"] = ndcg

    avg_latency_ms = (
        total_latency / eligible_targets * 1000
        if eligible_targets else 0
    )

    print(f"\nAverage recommendation latency: {avg_latency_ms:.4f} ms")

    row["avg_latency_ms"] = avg_latency_ms

    results.append(row)


validation = df[df["split"] == "validation"]
test = df[df["split"] == "test"]

evaluate(validation, "validation")
evaluate(test, "test")

output_path = Path("reports/item_knn_results.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
print("Item-KNN evaluation completed.")
