
import json
from pathlib import Path
from collections import defaultdict

import joblib
import torch

from src.models.gru4rec import GRU4Rec


class HybridRecommender:
    """
    SessionSense hybrid recommendation engine.

    Combines:
        1. Item-KNN candidate rankings
        2. GRU4Rec candidate rankings
        3. Weighted Reciprocal Rank Fusion (RRF)

    Frozen configuration selected using validation data:
        Candidate depth = 100
        KNN weight       = 1.00
        GRU weight       = 0.75
        RRF constant     = 60
        Final top-K      = 20
    """

    def __init__(
        self,
        root_dir=None,
        candidate_depth=100,
        knn_weight=1.0,
        gru_weight=0.75,
        rrf_k=60,
        max_length=50,
        device=None
    ):

        # ----------------------------------------------------
        # CONFIGURATION
        # ----------------------------------------------------

        self.root_dir = (
            Path(root_dir)
            if root_dir
            else Path(__file__).resolve().parents[2]
        )

        self.candidate_depth = candidate_depth
        self.knn_weight = knn_weight
        self.gru_weight = gru_weight
        self.rrf_k = rrf_k
        self.max_length = max_length

        self.device = (
            torch.device(device)
            if device
            else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        # ----------------------------------------------------
        # MODEL PATHS
        # ----------------------------------------------------

        self.knn_path = self.root_dir / "models/item_knn.pkl"
        self.gru_path = self.root_dir / "models/gru4rec_best.pth"
        self.vocab_path = (
            self.root_dir / "data/processed/item_vocab.json"
        )

        # ----------------------------------------------------
        # LOAD MODELS AND VOCABULARY
        # ----------------------------------------------------

        self._load_vocabulary()
        self._load_models()

    # ========================================================
    # LOAD VOCABULARY
    # ========================================================

    def _load_vocabulary(self):

        if not self.vocab_path.exists():
            raise FileNotFoundError(
                f"Vocabulary not found: {self.vocab_path}"
            )

        with open(self.vocab_path, "r", encoding="utf-8") as file:
            vocab = json.load(file)

        self.item_to_idx = vocab["item_to_idx"]

        self.idx_to_item = {
            int(index): int(item_id)
            for item_id, index in self.item_to_idx.items()
        }

        self.num_items = int(vocab["num_items"])

        if self.num_items != len(self.idx_to_item) + 2:
            raise ValueError(
                "Vocabulary size does not match expected "
                "PAD/UNK and real-item indices."
            )

        print("Vocabulary loaded.")
        print("Number of model items:", self.num_items)

    # ========================================================
    # LOAD TRAINED MODELS
    # ========================================================

    def _load_models(self):

        print("\nLoading SessionSense models...")
        print("Inference device:", self.device)

        if self.device.type == "cuda":
            print("GPU:", torch.cuda.get_device_name(0))

        if not self.knn_path.exists():
            raise FileNotFoundError(
                f"Item-KNN model not found: {self.knn_path}"
            )

        if not self.gru_path.exists():
            raise FileNotFoundError(
                f"GRU4Rec checkpoint not found: {self.gru_path}"
            )

        # Load Item-KNN
        self.knn_model = joblib.load(self.knn_path)

        # Load GRU4Rec checkpoint
        checkpoint = torch.load(
            self.gru_path,
            map_location=self.device,
            weights_only=True
        )

        if checkpoint["num_items"] != self.num_items:
            raise ValueError(
                "GRU checkpoint vocabulary size does not "
                "match item_vocab.json."
            )

        self.gru_model = GRU4Rec(
            num_items=checkpoint["num_items"],
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"]
        ).to(self.device)

        self.gru_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.gru_model.eval()

        print("Item-KNN loaded successfully.")
        print("GRU4Rec loaded successfully.")
        print("Hybrid recommender ready.")

    # ========================================================
    # VALIDATE AND NORMALIZE INPUT HISTORY
    # ========================================================

    @staticmethod
    def _normalize_history(item_history):

        if item_history is None:
            raise ValueError("Item history cannot be None.")

        history = []

        for item in item_history:

            # Reject booleans explicitly because bool is a subclass of int.
            if isinstance(item, bool):
                raise ValueError(
                    f"Invalid item ID: {item!r}. "
                    "Boolean values are not valid item IDs."
                )

            # Accept integers and integer-formatted strings only.
            if isinstance(item, int):
                item_id = item

            elif isinstance(item, str):
                try:
                    item_id = int(item.strip())
                except ValueError:
                    raise ValueError(
                        f"Invalid item ID: {item!r}. "
                        "Expected an integer item ID."
                    )

            else:
                raise ValueError(
                    f"Invalid item ID: {item!r}. "
                    "Expected an integer or integer-formatted string."
                )

            if item_id < 0:
                raise ValueError(
                    f"Invalid item ID: {item_id}. "
                    "Item IDs cannot be negative."
                )

            history.append(item_id)

        if not history:
            raise ValueError(
                "Item history cannot be empty. "
                "Provide at least one item."
            )

        return history
    # ========================================================
    # ENCODE ORIGINAL ITEM IDS
    # ========================================================

    def _encode_history(self, history):

        return [
            self.item_to_idx.get(str(item), 1)
            for item in history
        ]

    # ========================================================
    # GENERATE ITEM-KNN CANDIDATES
    # ========================================================

    def _generate_knn_candidates(
        self,
        original_history,
        encoded_history
    ):

        raw_candidates = self.knn_model.recommend(
            original_history,
            k=self.candidate_depth
        )

        seen_items = set(encoded_history)

        ranking = []
        ranking_seen = set(seen_items)

        for original_item in raw_candidates:

            item_idx = self.item_to_idx.get(
                str(original_item)
            )

            if item_idx is None or item_idx < 2:
                continue

            if item_idx in ranking_seen:
                continue

            ranking.append(item_idx)
            ranking_seen.add(item_idx)

        return ranking

    # ========================================================
    # GENERATE GRU4REC CANDIDATES
    # ========================================================

    def _generate_gru_candidates(self, encoded_history):

        # The GRU receives only the latest MAX_LENGTH items.
        model_history = encoded_history[-self.max_length:]

        input_tensor = torch.tensor(
            [model_history],
            dtype=torch.long,
            device=self.device
        )

        lengths = torch.tensor(
            [len(model_history)],
            dtype=torch.long,
            device=self.device
        )

        with torch.no_grad():

            scores = self.gru_model(
                input_tensor,
                lengths
            )

            # Exclude every previously seen item using the
            # complete history, not just the latest 50 items.
            seen_items = {
                item for item in encoded_history
                if item >= 2
            }

            if seen_items:

                seen_tensor = torch.tensor(
                    list(seen_items),
                    dtype=torch.long,
                    device=self.device
                )

                scores[0, seen_tensor] = float("-inf")

            # PAD and UNK are never valid recommendations.
            scores[:, :2] = float("-inf")

            available_items = self.num_items - 2
            candidate_count = min(
                self.candidate_depth,
                available_items
            )

            top_scores, top_indices = torch.topk(
                scores,
                k=candidate_count,
                dim=1
            )

            ranking = []

            for score, item_idx in zip(
                top_scores[0].tolist(),
                top_indices[0].tolist()
            ):

                if not torch.isfinite(torch.tensor(score)):
                    continue

                if item_idx < 2 or item_idx in seen_items:
                    continue

                ranking.append(item_idx)

        return ranking

    # ========================================================
    # WEIGHTED RECIPROCAL RANK FUSION
    # ========================================================

    def _rrf_fusion(self, knn_ranking, gru_ranking, top_k):

        scores = defaultdict(float)

        knn_ranks = {}
        gru_ranks = {}

        for rank, item_idx in enumerate(
            knn_ranking[:self.candidate_depth],
            start=1
        ):

            scores[item_idx] += (
                self.knn_weight / (self.rrf_k + rank)
            )

            knn_ranks[item_idx] = rank

        for rank, item_idx in enumerate(
            gru_ranking[:self.candidate_depth],
            start=1
        ):

            scores[item_idx] += (
                self.gru_weight / (self.rrf_k + rank)
            )

            gru_ranks[item_idx] = rank

        ranked_items = sorted(
            scores.keys(),
            key=lambda item_idx: (
                -scores[item_idx],
                item_idx
            )
        )

        results = []

        for item_idx in ranked_items[:top_k]:

            results.append({
                "item_id": self.idx_to_item[item_idx],
                "item_index": item_idx,
                "score": scores[item_idx],
                "knn_rank": knn_ranks.get(item_idx),
                "gru_rank": gru_ranks.get(item_idx)
            })

        return results

    # ========================================================
    # PUBLIC RECOMMENDATION FUNCTION
    # ========================================================

    def recommend(self, item_history, top_k=20):

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be a positive integer.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if top_k > self.num_items - 2:
            raise ValueError(
                "top_k exceeds the number of real vocabulary items."
            )

        # 1. Normalize original item IDs.
        original_history = self._normalize_history(item_history)

        # 2. Encode history for GRU4Rec.
        encoded_history = self._encode_history(original_history)

        # 3. Generate Item-KNN candidates.
        knn_ranking = self._generate_knn_candidates(
            original_history,
            encoded_history
        )

        # 4. Generate GRU4Rec candidates.
        gru_ranking = self._generate_gru_candidates(
            encoded_history
        )

        print("KNN candidates:", len(knn_ranking))
        print("GRU candidates:", len(gru_ranking))
        print(
            "Overlapping candidates:",
            len(set(knn_ranking) & set(gru_ranking))
        )

        # 5. Fuse rankings.
        recommendations = self._rrf_fusion(
            knn_ranking,
            gru_ranking,
            top_k
        )

        return recommendations


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    recommender = HybridRecommender()

    # Example history using original RetailRocket item IDs.
    sample_history = [6, 15, 16, 17, 19]

    recommendations = recommender.recommend(
        sample_history,
        top_k=20
    )

    print("\n" + "=" * 65)
    print("SESSIONSENSE - HYBRID RECOMMENDATIONS")
    print("=" * 65)

    print("\nInput history:", sample_history)

    print("\nRecommended items:")

    for rank, result in enumerate(recommendations, start=1):

        print(
            f"{rank:2}. Item: {result['item_id']} | "
            f"RRF Score: {result['score']:.6f} | "
            f"KNN Rank: {result['knn_rank']} | "
            f"GRU Rank: {result['gru_rank']}"
        )

    print("\nTotal recommendations:", len(recommendations))
