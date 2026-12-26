
import json
import math
import time
from pathlib import Path
from collections import defaultdict

import joblib
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.gru_dataset import SessionDataset, collate_fn
from src.models.gru4rec import GRU4Rec


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/sessions_split.csv"
VOCAB_PATH = ROOT / "data/processed/item_vocab.json"

KNN_PATH = ROOT / "models/item_knn.pkl"
GRU_PATH = ROOT / "models/gru4rec_best.pth"

REPORT_DIR = ROOT / "reports"

MAX_LENGTH = 50
BATCH_SIZE = 64

EVALUATION_K = [5, 10, 20]

CANDIDATE_DEPTHS = [20, 50, 100]
KNN_WEIGHT = 1.0
GRU_WEIGHTS = [0.25, 0.50, 0.75, 1.0, 1.5, 2.0]
RRF_K = 60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATA LOADING
# ============================================================

def load_validation_data():

    print("\n[1/5] Loading validation data...")

    df = pd.read_csv(DATA_PATH)

    sequences = df.loc[
        df["split"] == "validation",
        "item_sequence"
    ].tolist()

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    item_to_idx = vocab["item_to_idx"]

    dataset = SessionDataset(
        sequences,
        vocab,
        max_length=MAX_LENGTH
    )

    print("Validation sessions:", len(sequences))
    print("Validation examples:", len(dataset))

    return sequences, vocab, item_to_idx, dataset


# ============================================================
# MODEL LOADING
# ============================================================

def load_models():

    print("\n[2/5] Loading trained models...")

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    knn_model = joblib.load(KNN_PATH)

    checkpoint = torch.load(
        GRU_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    gru_model = GRU4Rec(
        num_items=checkpoint["num_items"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"]
    ).to(DEVICE)

    gru_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    gru_model.eval()

    print("Item-KNN loaded.")
    print("GRU4Rec loaded.")

    return knn_model, gru_model, checkpoint


# ============================================================
# PREPARE ITEM-KNN CANDIDATES
# ============================================================

def generate_knn_candidates(
    sequences,
    dataset,
    knn_model,
    item_to_idx
):

    print("\n[3/5] Generating Item-KNN candidates...")

    all_candidates = []
    all_targets = []
    all_histories = []

    start_time = time.perf_counter()

    for session_idx, position in dataset.samples:

        # Original item IDs are required by Item-KNN.
        raw_sequence = list(
            map(int, sequences[session_idx].split())
        )

        full_history = raw_sequence[:position]
        target = raw_sequence[position]

        # Keep the full encoded history for seen-item exclusion.
        encoded_history = dataset.sessions[session_idx][:position]

        recommendations = knn_model.recommend(
            full_history,
            k=max(CANDIDATE_DEPTHS)
        )

        # Convert original item IDs to vocabulary indices.
        candidate_indices = []

        for item in recommendations:

            item_idx = item_to_idx.get(str(item))

            if item_idx is None:
                continue

            if item_idx < 2:
                continue

            if item_idx in encoded_history:
                continue

            if item_idx not in candidate_indices:
                candidate_indices.append(item_idx)

        all_candidates.append(candidate_indices)
        all_targets.append(item_to_idx[str(target)])
        all_histories.append(encoded_history)

    elapsed = time.perf_counter() - start_time

    print("Item-KNN candidate generation completed.")
    print(f"Time: {elapsed:.2f} seconds")

    return (
        all_candidates,
        all_targets,
        all_histories
    )


# ============================================================
# GENERATE GRU CANDIDATES
# ============================================================

def generate_gru_candidates(
    dataset,
    gru_model,
    all_histories
):

    print("\n[4/5] Generating GRU4Rec candidates...")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    all_candidates = []

    start_time = time.perf_counter()

    offset = 0

    with torch.no_grad():

        for inputs, lengths, targets in loader:

            inputs = inputs.to(
                DEVICE,
                non_blocking=True
            )

            lengths = lengths.to(
                DEVICE,
                non_blocking=True
            )

            scores = gru_model(inputs, lengths)

            # Exclude every item from the COMPLETE history,
            # including items older than the latest 50.
            seen_mask = torch.zeros_like(
                scores,
                dtype=torch.bool
            )

            batch_size = inputs.size(0)

            for row in range(batch_size):

                history = all_histories[offset + row]

                if history:
                    history_tensor = torch.tensor(
                        history,
                        dtype=torch.long,
                        device=DEVICE
                    )

                    seen_mask[row, history_tensor] = True

            scores.masked_fill_(
                seen_mask,
                float("-inf")
            )

            scores[:, :2] = float("-inf")

            top_indices = torch.topk(
                scores,
                k=max(CANDIDATE_DEPTHS),
                dim=1
            ).indices

            batch_candidates = top_indices.cpu().tolist()

            all_candidates.extend(batch_candidates)

            offset += batch_size

    elapsed = time.perf_counter() - start_time

    print("GRU4Rec candidate generation completed.")
    print(f"Time: {elapsed:.2f} seconds")

    if len(all_candidates) != len(dataset):
        raise ValueError(
            "GRU candidate count does not match validation examples."
        )

    return all_candidates


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(rankings, targets):

    result = {
        "eligible_examples": len(targets)
    }

    total = len(targets)

    for k in EVALUATION_K:

        hits = 0
        reciprocal_rank = 0.0
        ndcg = 0.0

        for ranking, target in zip(rankings, targets):

            try:
                rank = ranking.index(target) + 1
            except ValueError:
                rank = None

            if rank is not None and rank <= k:

                hits += 1
                reciprocal_rank += 1.0 / rank
                ndcg += 1.0 / math.log2(rank + 1)

        result[f"Recall@{k}"] = hits / total
        result[f"MRR@{k}"] = reciprocal_rank / total
        result[f"NDCG@{k}"] = ndcg / total

    return result


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    knn_ranking,
    gru_ranking,
    knn_weight,
    gru_weight,
    candidate_depth
):

    scores = defaultdict(float)

    knn_candidates = knn_ranking[:candidate_depth]
    gru_candidates = gru_ranking[:candidate_depth]

    # RRF uses 1-based ranks.
    for rank, item in enumerate(knn_candidates, start=1):

        scores[item] += (
            knn_weight / (RRF_K + rank)
        )

    for rank, item in enumerate(gru_candidates, start=1):

        scores[item] += (
            gru_weight / (RRF_K + rank)
        )

    # Deterministic tie-breaking.
    fused_ranking = sorted(
        scores.keys(),
        key=lambda item: (-scores[item], item)
    )

    return fused_ranking[:20]


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)
    print("SESSIONSENSE - ITEM-KNN + GRU4REC HYBRID VALIDATION")
    print("=" * 65)

    total_start = time.perf_counter()

    (
        sequences,
        vocab,
        item_to_idx,
        dataset
    ) = load_validation_data()

    knn_model, gru_model, checkpoint = load_models()

    (
        knn_candidates,
        targets,
        all_histories
    ) = generate_knn_candidates(
        sequences,
        dataset,
        knn_model,
        item_to_idx
    )

    gru_candidates = generate_gru_candidates(
        dataset,
        gru_model,
        all_histories
    )

    if len(knn_candidates) != len(gru_candidates):
        raise ValueError("KNN and GRU example counts differ.")

    if len(targets) != len(dataset):
        raise ValueError("Target count does not match dataset.")

    print("\nCandidate alignment: VERIFIED")
    print("Eligible examples:", len(targets))

    # --------------------------------------------------------
    # STANDALONE BASELINES
    # --------------------------------------------------------

    print("\nCalculating standalone baselines...")

    knn_baseline = [
        ranking[:20]
        for ranking in knn_candidates
    ]

    gru_baseline = [
        ranking[:20]
        for ranking in gru_candidates
    ]

    rows = []

    knn_metrics = calculate_metrics(
        knn_baseline,
        targets
    )

    knn_metrics.update({
        "model": "Item-KNN",
        "candidate_depth": 20,
        "knn_weight": 1.0,
        "gru_weight": 0.0
    })

    rows.append(knn_metrics)

    gru_metrics = calculate_metrics(
        gru_baseline,
        targets
    )

    gru_metrics.update({
        "model": "GRU4Rec",
        "candidate_depth": 20,
        "knn_weight": 0.0,
        "gru_weight": 1.0
    })

    rows.append(gru_metrics)

    # --------------------------------------------------------
    # HYBRID EXPERIMENTS
    # --------------------------------------------------------

    print("\nRunning RRF experiments...")

    for depth in CANDIDATE_DEPTHS:

        for gru_weight in GRU_WEIGHTS:

            print(
                f"Depth={depth:3d} | "
                f"KNN weight={KNN_WEIGHT:.2f} | "
                f"GRU weight={gru_weight:.2f}"
            )

            fused_rankings = []

            for knn_ranking, gru_ranking in zip(
                knn_candidates,
                gru_candidates
            ):

                fused = reciprocal_rank_fusion(
                    knn_ranking=knn_ranking,
                    gru_ranking=gru_ranking,
                    knn_weight=KNN_WEIGHT,
                    gru_weight=gru_weight,
                    candidate_depth=depth
                )

                fused_rankings.append(fused)

            metrics = calculate_metrics(
                fused_rankings,
                targets
            )

            metrics.update({
                "model": "Item-KNN + GRU4Rec RRF",
                "candidate_depth": depth,
                "knn_weight": KNN_WEIGHT,
                "gru_weight": gru_weight
            })

            rows.append(metrics)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df = pd.DataFrame(rows)

    results_path = (
        REPORT_DIR / "hybrid_validation_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # --------------------------------------------------------
    # BEST HYBRID
    # --------------------------------------------------------

    hybrid_df = results_df[
        results_df["model"] == "Item-KNN + GRU4Rec RRF"
    ].copy()

    hybrid_df = hybrid_df.sort_values(
        by=["Recall@20", "NDCG@20", "MRR@20"],
        ascending=False
    )

    best = hybrid_df.iloc[0]

    best_path = (
        REPORT_DIR / "hybrid_validation_best.csv"
    )

    hybrid_df.head(1).to_csv(
        best_path,
        index=False
    )

    # --------------------------------------------------------
    # MARKDOWN REPORT
    # --------------------------------------------------------

    report_path = (
        REPORT_DIR / "hybrid_validation_report.md"
    )

    report_lines = [
        "# SessionSense - Hybrid Validation Report",
        "",
        "## Evaluation protocol",
        "",
        f"- Validation examples: {len(targets):,}",
        f"- Candidate depths: {CANDIDATE_DEPTHS}",
        f"- KNN weight: {KNN_WEIGHT}",
        f"- GRU weights: {GRU_WEIGHTS}",
        f"- RRF constant: {RRF_K}",
        "- Evaluation split: validation only",
        "- Previously seen items excluded using full session history",
        "- GRU input limited to the latest 50 items",
        "",
        "## Standalone baselines",
        "",
        results_df[
            results_df["model"].isin(["Item-KNN", "GRU4Rec"])
        ].to_markdown(index=False),
        "",
        "## Best hybrid configuration",
        "",
        f"- Candidate depth: {int(best['candidate_depth'])}",
        f"- KNN weight: {best['knn_weight']}",
        f"- GRU weight: {best['gru_weight']}",
        f"- Recall@20: {best['Recall@20']:.6f}",
        f"- MRR@20: {best['MRR@20']:.6f}",
        f"- NDCG@20: {best['NDCG@20']:.6f}",
        "",
        "## All hybrid configurations",
        "",
        hybrid_df.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "The best hybrid must be compared with both standalone "
        "baselines. A hybrid is useful only if its validation "
        "ranking quality justifies its additional complexity "
        "and inference cost.",
        "",
        "The validation results are for model selection only. "
        "Do not use them as final test performance.",
    ]

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STANDALONE BASELINES")
    print("=" * 65)

    print(
        results_df[
            results_df["model"].isin(["Item-KNN", "GRU4Rec"])
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("TOP 10 HYBRID CONFIGURATIONS")
    print("=" * 65)

    print(
        hybrid_df.head(10).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("BEST HYBRID CONFIGURATION")
    print("=" * 65)

    print("Candidate depth:", int(best["candidate_depth"]))
    print("KNN weight:", best["knn_weight"])
    print("GRU weight:", best["gru_weight"])
    print(f"Recall@20: {best['Recall@20']:.6f}")
    print(f"MRR@20:    {best['MRR@20']:.6f}")
    print(f"NDCG@20:   {best['NDCG@20']:.6f}")

    baseline_recall = knn_metrics["Recall@20"]
    improvement = (
        (best["Recall@20"] - baseline_recall)
        / baseline_recall * 100
        if baseline_recall else 0
    )

    print(
        f"\nRecall@20 change vs Item-KNN: "
        f"{improvement:+.2f}%"
    )

    total_elapsed = time.perf_counter() - total_start

    print(f"\nTotal experiment time: {total_elapsed:.2f}s")

    print("\nReports saved:")
    print(results_path)
    print(best_path)
    print(report_path)

    print("\nHybrid validation experiment completed.")


if __name__ == "__main__":
    main()
