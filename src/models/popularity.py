
from collections import Counter


class PopularityRecommender:

    def __init__(self):
        self.item_counts = Counter()
        self.ranked_items = []
        self.item_ranks = {}

    def fit(self, sequences):
        """
        Learn item popularity from training sequences.
        Each item occurrence contributes one interaction.
        """

        self.item_counts.clear()

        for sequence in sequences:
            self.item_counts.update(sequence)

        # Most popular items first.
        # Item ID provides deterministic tie-breaking.
        self.ranked_items = sorted(
            self.item_counts.items(),
            key=lambda x: (-x[1], x[0])
        )

        self.ranked_items = [
            item_id for item_id, count in self.ranked_items
        ]

        self.item_ranks = {
            item_id: rank
            for rank, item_id in enumerate(
                self.ranked_items, start=1
            )
        }

        return self

    def recommend(self, k=10):
        """Return the top K globally popular items."""
        return self.ranked_items[:k]
