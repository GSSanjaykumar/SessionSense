from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt
import heapq


class ItemKNNRecommender:

    def __init__(self, max_session_items=30):
        self.max_session_items = max_session_items
        self.item_counts = Counter()
        self.cooccurrence = Counter()
        self.similarity = defaultdict(dict)
        self.popular_items = []

    def fit(self, sequences):
        print("Building item co-occurrence statistics...")

        for sequence in sequences:

            # Keep all unique items for complete training vocabulary.
            all_items = list(dict.fromkeys(sequence))

            # Count every training item before truncation.
            self.item_counts.update(all_items)

            # Limit only co-occurrence calculations.
            items = all_items[-self.max_session_items:]


            # Count item pairs occurring in the same session.
            for item_a, item_b in combinations(sorted(items), 2):
                self.cooccurrence[(item_a, item_b)] += 1

        print("Calculating item similarities...")

        for (item_a, item_b), co_count in self.cooccurrence.items():

            denominator = sqrt(
                self.item_counts[item_a] *
                self.item_counts[item_b]
            )

            score = co_count / denominator

            self.similarity[item_a][item_b] = score
            self.similarity[item_b][item_a] = score

        self.popular_items = [
            item for item, count
            in self.item_counts.most_common()
        ]

        print("Item-KNN training completed.")

        return self

    def recommend(self, session_items, k=10):

        scores = Counter()

        # Exclude items already present in the session.
        seen_items = set(session_items)

        recent_items = list(dict.fromkeys(session_items))[-10:]

        for item in recent_items:
            neighbors = self.similarity.get(item, {})

            for candidate, similarity_score in neighbors.items():

                if candidate not in seen_items:
                    scores[candidate] += similarity_score

        recommendations = heapq.nlargest(
            k,
            scores,
            key=lambda item: (scores[item], -item)
        )

        selected = set(recommendations)

        # Popularity fallback, also excluding previously seen items.
        for item in self.popular_items:

            if len(recommendations) >= k:
                break

            if item not in seen_items and item not in selected:
                recommendations.append(item)
                selected.add(item)

        return recommendations