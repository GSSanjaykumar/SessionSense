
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
# FROZEN CONFIGURATION - DO NOT TUNE ON TEST
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/sessions_split.csv"
VOCAB_PATH = ROOT / "data/processed/item_vocab.json"

KNN_PATH = ROOT / "models/item_knn.pkl"
GRU_PATH = ROOT / "models/gru4rec_best.pth"

REPORT_DIR = ROOT / "reports"

SPLIT = "test"

MAX_LENGTH = 50
BATCH_SIZE = 64

EVALUATION_K = [5, 10, 20]

CANDIDATE_DEPTH = 100

KNN_WEIGHT = 1.0
GRU_WEIGHT = 0.75
RRF_K = 60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HELPERS
# ============================================================

def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def calculate_metrics(rankings, targets):

    total = len(targets)

    metrics = {
        "eligible_examples": total
    }

    for k in EVALUATION_K:

        hits = 0
        mrr = 0.0
        ndcg = 0.0

        for ranking, target in zip(rankings, targets):

            try:
                rank = ranking.index(target) + 1
            except ValueError:
                rank = None

            if rank is not None and rank <= k:

                hits += 1
                mrr += 1.0 / rank
                ndcg += 1.0 / math.log2(rank + 1)

        metrics[f"Recall@{k}"] = hits / total
        metrics[f"MRR@{k}"] = mrr / total
        metrics[f"NDCG@{k}"] = ndcg / total

    return metrics

def analyze_gru_contribution(
    knn_candidates,
    gru_candidates,
    hybrid_rankings,
    targets
):
    """
    Analyze GRU4Rec's contribution to the frozen hybrid.

    All comparisons use the final top 20 recommendations.
    Candidate membership uses the full candidate lists.
    """

    rows = []

    for example_idx, (
        knn_ranking,
        gru_ranking,
        hybrid_ranking,
        target
    ) in enumerate(zip(
        knn_candidates,
        gru_candidates,
        hybrid_rankings,
        targets
    )):

        knn_top20 = knn_ranking[:20]
        gru_top20 = gru_ranking[:20]
        hybrid_top20 = hybrid_ranking[:20]

        knn_set = set(knn_ranking)
        gru_set = set(gru_ranking)

        # Recommendations in the hybrid's top 20.
        # Classify them by which candidate lists contain them.
        gru_only_items = [
            item for item in hybrid_top20
            if item in gru_set and item not in knn_set
        ]

        knn_only_items = [
            item for item in hybrid_top20
            if item in knn_set and item not in gru_set
        ]

        shared_items = [
            item for item in hybrid_top20
            if item in knn_set and item in gru_set
        ]

        # Standalone and hybrid success.
        knn_hit = target in knn_top20
        gru_hit = target in gru_top20
        hybrid_hit = target in hybrid_top20

        # A hybrid rescue means the hybrid finds the target
        # even though standalone KNN's top 20 did not.
        hybrid_rescued = hybrid_hit and not knn_hit

        hybrid_lost = knn_hit and not hybrid_hit

        rows.append({
            "example_index": example_idx,
            "target_item_index": target,

            "knn_hit_at20": knn_hit,
            "gru_hit_at20": gru_hit,
            "hybrid_hit_at20": hybrid_hit,

            "hybrid_rescued_by_fusion": hybrid_rescued,
            "hybrid_lost_knn_hit": hybrid_lost,

            "gru_only_items_in_hybrid_top20": len(gru_only_items),
            "knn_only_items_in_hybrid_top20": len(knn_only_items),
            "shared_items_in_hybrid_top20": len(shared_items),

            "has_gru_only_item_in_hybrid_top20": (
                len(gru_only_items) > 0
            ),

            "has_gru_candidate_in_hybrid_top20": any(
                item in gru_set for item in hybrid_top20
            ),

            "target_rank_knn": (
                knn_top20.index(target) + 1
                if knn_hit else None
            ),

            "target_rank_gru": (
                gru_top20.index(target) + 1
                if gru_hit else None
            ),

            "target_rank_hybrid": (
                hybrid_top20.index(target) + 1
                if hybrid_hit else None
            )
        })

    details = pd.DataFrame(rows)

    total = len(details)

    if total == 0:
        raise ValueError("No examples available for contribution analysis.")

    # Success categories for standalone KNN and GRU.
    knn_hits = int(details["knn_hit_at20"].sum())
    gru_hits = int(details["gru_hit_at20"].sum())
    hybrid_hits = int(details["hybrid_hit_at20"].sum())

    both_hits = int(
        (
            details["knn_hit_at20"]
            & details["gru_hit_at20"]
        ).sum()
    )

    knn_only_hits = int(
        (
            details["knn_hit_at20"]
            & ~details["gru_hit_at20"]
        ).sum()
    )

    gru_only_hits = int(
        (
            details["gru_hit_at20"]
            & ~details["knn_hit_at20"]
        ).sum()
    )

    neither_hits = int(
        (
            ~details["knn_hit_at20"]
            & ~details["gru_hit_at20"]
        ).sum()
    )

    rescued = int(
        details["hybrid_rescued_by_fusion"].sum()
    )

    lost = int(
        details["hybrid_lost_knn_hit"].sum()
    )

    examples_with_gru_only = int(
        details["has_gru_only_item_in_hybrid_top20"].sum()
    )

    examples_with_gru_candidate = int(
        details["has_gru_candidate_in_hybrid_top20"].sum()
    )

    total_gru_only_items = int(
        details["gru_only_items_in_hybrid_top20"].sum()
    )

    total_shared_items = int(
        details["shared_items_in_hybrid_top20"].sum()
    )

    summary = {
        "test_examples": total,

        "examples_with_gru_only_recommendations": (
            examples_with_gru_only
        ),

        "gru_only_recommendation_example_rate": (
            examples_with_gru_only / total
        ),

        "total_gru_only_recommendations": total_gru_only_items,

        "average_gru_only_recommendations_per_example": (
            total_gru_only_items / total
        ),

        "examples_with_any_gru_candidate_in_hybrid_top20": (
            examples_with_gru_candidate
        ),

        "any_gru_candidate_example_rate": (
            examples_with_gru_candidate / total
        ),

        "total_shared_recommendations": total_shared_items,

        "average_shared_recommendations_per_example": (
            total_shared_items / total
        ),

        "knn_hits_at20": knn_hits,
        "gru_hits_at20": gru_hits,
        "hybrid_hits_at20": hybrid_hits,

        "both_knn_and_gru_success": both_hits,
        "knn_only_success": knn_only_hits,
        "gru_only_success": gru_only_hits,
        "neither_model_success": neither_hits,

        "hybrid_rescued_examples_vs_knn": rescued,
        "hybrid_rescue_rate": rescued / total,

        "hybrid_lost_knn_successes": lost,
    }

    return summary, details


def rrf_fusion(knn_ranking, gru_ranking):

    scores = defaultdict(float)

    for rank, item in enumerate(
        knn_ranking[:CANDIDATE_DEPTH],
        start=1
    ):
        scores[item] += KNN_WEIGHT / (RRF_K + rank)

    for rank, item in enumerate(
        gru_ranking[:CANDIDATE_DEPTH],
        start=1
    ):
        scores[item] += GRU_WEIGHT / (RRF_K + rank)

    return sorted(
        scores.keys(),
        key=lambda item: (-scores[item], item)
    )[:20]



def analyze_hybrid_rank_movement(
    knn_candidates,
    gru_candidates,
    hybrid_rankings,
    targets
):
    """
    Analyse how RRF changes the positions of shared items
    and actual next-item targets compared with Item-KNN.

    This is descriptive test-set analysis only.
    It does not tune or modify the frozen recommender.
    """

    records = []

    for knn, gru, hybrid, target in zip(
        knn_candidates,
        gru_candidates,
        hybrid_rankings,
        targets
    ):

        knn_rank = {
            item: rank
            for rank, item in enumerate(knn, start=1)
        }

        gru_rank = {
            item: rank
            for rank, item in enumerate(gru, start=1)
        }

        hybrid_rank = {
            item: rank
            for rank, item in enumerate(hybrid, start=1)
        }

        # Shared candidates that actually appear in hybrid top 20.
        shared_top20 = [
            item
            for item in hybrid
            if item in knn_rank and item in gru_rank
        ]

        promoted = 0
        demoted = 0
        unchanged = 0
        rank_gains = []

        for item in shared_top20:

            original_rank = knn_rank[item]
            final_rank = hybrid_rank[item]

            # Positive gain means the item moved upward.
            rank_gain = original_rank - final_rank
            rank_gains.append(rank_gain)

            if rank_gain > 0:
                promoted += 1
            elif rank_gain < 0:
                demoted += 1
            else:
                unchanged += 1

        # Actual next-item target positions.
        target_knn_rank = knn_rank.get(target)
        target_gru_rank = gru_rank.get(target)
        target_hybrid_rank = hybrid_rank.get(target)

        target_in_both = (
            target_knn_rank is not None
            and target_gru_rank is not None
        )

        target_rank_gain = None

        if (
            target_knn_rank is not None
            and target_hybrid_rank is not None
        ):
            target_rank_gain = (
                target_knn_rank - target_hybrid_rank
            )

        target_promoted_into_top20 = (
            target_hybrid_rank is not None
            and (
                target_knn_rank is None
                or target_knn_rank > 20
            )
        )

        records.append({

            "shared_items_in_hybrid_top20": len(shared_top20),

            "shared_items_promoted": promoted,
            "shared_items_demoted": demoted,
            "shared_items_unchanged": unchanged,

            "average_shared_rank_gain": (
                sum(rank_gains) / len(rank_gains)
                if rank_gains else None
            ),

            "target_knn_rank": target_knn_rank,
            "target_gru_rank": target_gru_rank,
            "target_hybrid_rank": target_hybrid_rank,

            "target_in_both_candidate_lists": target_in_both,

            "target_promoted_into_hybrid_top20": (
                target_promoted_into_top20
            ),

            "target_rank_gain_vs_knn": target_rank_gain,

            "target_rank_improved": (
                target_rank_gain is not None
                and target_rank_gain > 0
            ),

            "target_rank_worsened": (
                target_rank_gain is not None
                and target_rank_gain < 0
            ),

            "target_rank_unchanged": (
                target_rank_gain == 0
                if target_rank_gain is not None
                else False
            )
        })

    df = pd.DataFrame(records)

    total = len(df)

    shared_top20_total = int(
        df["shared_items_in_hybrid_top20"].sum()
    )

    shared_promoted_total = int(
        df["shared_items_promoted"].sum()
    )

    shared_demoted_total = int(
        df["shared_items_demoted"].sum()
    )

    shared_unchanged_total = int(
        df["shared_items_unchanged"].sum()
    )

    target_both_count = int(
        df["target_in_both_candidate_lists"].sum()
    )

    target_hybrid_hits = int(
        df["target_hybrid_rank"].notna().sum()
    )

    target_promotions = int(
        df["target_promoted_into_hybrid_top20"].sum()
    )

    target_improved = int(
        df["target_rank_improved"].sum()
    )

    target_worsened = int(
        df["target_rank_worsened"].sum()
    )

    target_unchanged = int(
        df["target_rank_unchanged"].sum()
    )

    target_comparable = int(
        df["target_rank_gain_vs_knn"].notna().sum()
    )

    summary = {

        "test_examples": total,

        "shared_items_in_hybrid_top20": shared_top20_total,
        "shared_items_promoted": shared_promoted_total,
        "shared_items_demoted": shared_demoted_total,
        "shared_items_unchanged": shared_unchanged_total,

        "shared_item_promotion_rate": (
            shared_promoted_total / shared_top20_total
            if shared_top20_total else 0
        ),

        "average_shared_rank_gain": (
            df["average_shared_rank_gain"].mean()
        ),

        "targets_present_in_both_candidate_lists": (
            target_both_count
        ),

        "target_shared_candidate_rate": (
            target_both_count / total if total else 0
        ),

        "targets_in_hybrid_top20": target_hybrid_hits,

        "targets_promoted_into_hybrid_top20": (
            target_promotions
        ),

        "targets_with_comparable_knn_and_hybrid_rank": (
            target_comparable
        ),

        "target_rank_improved": target_improved,
        "target_rank_worsened": target_worsened,
        "target_rank_unchanged": target_unchanged,

        "target_rank_improvement_rate": (
            target_improved / target_comparable
            if target_comparable else 0
        ),

        "average_target_rank_gain": (
            df["target_rank_gain_vs_knn"].mean()
        )
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        REPORT_DIR / "hybrid_rank_movement.csv"
    )

    report_path = (
        REPORT_DIR / "hybrid_rank_movement.md"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    report = [
        "# SessionSense - Hybrid Rank Movement Analysis",
        "",
        "## Methodology",
        "",
        "This analysis compares the frozen RRF ranking with "
        "the original Item-KNN candidate ranking.",
        "",
        "A positive rank gain means an item moved upward. "
        "For example, moving from rank 15 to rank 7 gives "
        "a rank gain of +8.",
        "",
        "Only shared items appearing in the final hybrid top 20 "
        "are included in the shared-item movement counts.",
        "",
        "Target rank comparisons are calculated when the target "
        "has a rank in both the Item-KNN candidate list and "
        "the final hybrid top 20.",
        "",
        "## Results",
        ""
    ]

    for key, value in summary.items():

        if isinstance(value, float):
            report.append(f"- {key}: {value:.6f}")
        else:
            report.append(f"- {key}: {value}")

    report.extend([
        "",
        "## Interpretation",
        "",
        "Positive rank gain indicates upward movement relative "
        "to Item-KNN. Negative rank gain indicates downward movement.",
        "",
        "Target promotions count cases where the target was absent "
        "from the Item-KNN candidate list or ranked below 20, "
        "but entered the hybrid top 20.",
        "",
        "The frozen model configuration was not changed.",
        ""
    ])

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 68)
    print("HYBRID RANK MOVEMENT ANALYSIS")
    print("=" * 68)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nRank movement reports saved:")
    print(csv_path)
    print(report_path)

    return df, summary


# ============================================================
# LOAD DATA
# ============================================================

def load_test_data():

    print("\n[1/5] Loading test data...")

    df = pd.read_csv(DATA_PATH)

    sequences = df.loc[
        df["split"] == SPLIT,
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

    print("Test sessions:", len(sequences))
    print("Eligible test examples:", len(dataset))

    return sequences, vocab, item_to_idx, dataset


# ============================================================
# LOAD MODELS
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

    return knn_model, gru_model


# ============================================================
# GENERATE ITEM-KNN CANDIDATES
# ============================================================

def generate_knn_candidates(
    sequences,
    dataset,
    knn_model,
    item_to_idx
):

    print("\n[3/5] Generating Item-KNN rankings...")

    candidates = []
    targets = []
    histories = []

    start = time.perf_counter()

    for session_idx, position in dataset.samples:

        raw_sequence = list(
            map(int, sequences[session_idx].split())
        )

        full_history = raw_sequence[:position]
        target = raw_sequence[position]

        encoded_history = (
            dataset.sessions[session_idx][:position]
        )

        raw_recommendations = knn_model.recommend(
            full_history,
            k=CANDIDATE_DEPTH
        )

        ranking = []
        ranking_seen = set(encoded_history)

        for item in raw_recommendations:

            item_idx = item_to_idx.get(str(item))

            if item_idx is None or item_idx < 2:
                continue

            if item_idx in ranking_seen:
                continue

            ranking.append(item_idx)
            ranking_seen.add(item_idx)

        candidates.append(ranking)
        targets.append(item_to_idx[str(target)])
        histories.append(encoded_history)

    elapsed = time.perf_counter() - start

    print(f"Item-KNN time: {elapsed:.3f} seconds")
    print(
        f"Item-KNN average: "
        f"{elapsed * 1000 / len(dataset):.4f} ms/example"
    )

    return candidates, targets, histories, elapsed


# ============================================================
# GENERATE GRU CANDIDATES
# ============================================================

def generate_gru_candidates(
    dataset,
    gru_model,
    histories
):

    print("\n[4/5] Generating GRU4Rec rankings...")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    candidates = []

    synchronize()
    start = time.perf_counter()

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

            # Exclude all items from complete history,
            # not only the latest 50 input tokens.
            seen_mask = torch.zeros_like(
                scores,
                dtype=torch.bool
            )

            for row in range(inputs.size(0)):

                history = histories[offset + row]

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

            top_items = torch.topk(
                scores,
                k=CANDIDATE_DEPTH,
                dim=1
            ).indices

            candidates.extend(
                top_items.cpu().tolist()
            )

            offset += inputs.size(0)

    synchronize()
    elapsed = time.perf_counter() - start

    if len(candidates) != len(dataset):
        raise ValueError(
            "GRU candidate count does not match test examples."
        )

    print(f"GRU4Rec time: {elapsed:.3f} seconds")
    print(
        f"GRU4Rec average: "
        f"{elapsed * 1000 / len(dataset):.4f} ms/example"
    )

    return candidates, elapsed


# ============================================================
# MAIN TEST EVALUATION
# ============================================================

def main():

    print("=" * 68)
    print("SESSIONSENSE - FROZEN HYBRID TEST EVALUATION")
    print("=" * 68)

    print("\nFrozen configuration:")
    print("Candidate depth:", CANDIDATE_DEPTH)
    print("KNN weight:", KNN_WEIGHT)
    print("GRU weight:", GRU_WEIGHT)
    print("RRF constant:", RRF_K)

    total_start = time.perf_counter()

    (
        sequences,
        vocab,
        item_to_idx,
        dataset
    ) = load_test_data()

    knn_model, gru_model = load_models()

    (
        knn_candidates,
        targets,
        histories,
        knn_elapsed
    ) = generate_knn_candidates(
        sequences,
        dataset,
        knn_model,
        item_to_idx
    )

    gru_candidates, gru_elapsed = generate_gru_candidates(
        dataset,
        gru_model,
        histories
    )

    if not (
        len(knn_candidates)
        == len(gru_candidates)
        == len(targets)
        == len(dataset)
    ):
        raise ValueError("Model example alignment failed.")

    print("\nCandidate alignment: VERIFIED")
    print("Test examples:", len(targets))

    # --------------------------------------------------------
    # STANDALONE BASELINES
    # --------------------------------------------------------

    print("\nCalculating standalone baselines...")

    knn_rankings = [
        ranking[:20]
        for ranking in knn_candidates
    ]

    gru_rankings = [
        ranking[:20]
        for ranking in gru_candidates
    ]

    knn_metrics = calculate_metrics(
        knn_rankings,
        targets
    )

    knn_metrics.update({
        "model": "Item-KNN",
        "candidate_depth": 20,
        "knn_weight": 1.0,
        "gru_weight": 0.0
    })

    gru_metrics = calculate_metrics(
        gru_rankings,
        targets
    )

    gru_metrics.update({
        "model": "GRU4Rec",
        "candidate_depth": 20,
        "knn_weight": 0.0,
        "gru_weight": 1.0
    })

    # --------------------------------------------------------
    # FROZEN HYBRID
    # --------------------------------------------------------

    print("\nGenerating frozen hybrid rankings...")

    fusion_start = time.perf_counter()

    hybrid_rankings = [
        rrf_fusion(knn_ranking, gru_ranking)
        for knn_ranking, gru_ranking in zip(
            knn_candidates,
            gru_candidates
        )
    ]

    rank_movement_df, rank_movement_summary = (
    analyze_hybrid_rank_movement(
        knn_candidates,
        gru_candidates,
        hybrid_rankings,
        targets
    )
)

    fusion_elapsed = time.perf_counter() - fusion_start

    hybrid_metrics = calculate_metrics(
        hybrid_rankings,
        targets
    )

        # --------------------------------------------------------
    # GRU CONTRIBUTION ANALYSIS
    # --------------------------------------------------------

    print("\nAnalyzing GRU4Rec contribution...")

    contribution_summary, contribution_details = (
        analyze_gru_contribution(
            knn_candidates,
            gru_candidates,
            hybrid_rankings,
            targets
        )
    )

    print("\nGRU CONTRIBUTION SUMMARY")
    print("=" * 68)

    for key, value in contribution_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    hybrid_metrics.update({
        "model": "Item-KNN + GRU4Rec RRF",
        "candidate_depth": CANDIDATE_DEPTH,
        "knn_weight": KNN_WEIGHT,
        "gru_weight": GRU_WEIGHT
    })

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    results = pd.DataFrame([
        knn_metrics,
        gru_metrics,
        hybrid_metrics
    ])

    print("\n" + "=" * 68)
    print("FINAL TEST RESULTS")
    print("=" * 68)

    print(
        results[
            [
                "model",
                "Recall@5",
                "Recall@10",
                "Recall@20",
                "MRR@20",
                "NDCG@20"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # IMPROVEMENT
    # --------------------------------------------------------

    baseline_recall = knn_metrics["Recall@20"]
    hybrid_recall = hybrid_metrics["Recall@20"]

    improvement = (
        (hybrid_recall - baseline_recall)
        / baseline_recall * 100
        if baseline_recall else 0
    )

    print(
        f"\nHybrid Recall@20 change vs Item-KNN: "
        f"{improvement:+.2f}%"
    )

    # --------------------------------------------------------
    # TIMING
    # --------------------------------------------------------

    timing = {
        "test_examples": len(dataset),
        "knn_candidate_generation_seconds": knn_elapsed,
        "gru_candidate_generation_seconds": gru_elapsed,
        "rrf_fusion_seconds": fusion_elapsed,
        "knn_ms_per_example": (
            knn_elapsed * 1000 / len(dataset)
        ),
        "gru_ms_per_example": (
            gru_elapsed * 1000 / len(dataset)
        ),
        "rrf_ms_per_example": (
            fusion_elapsed * 1000 / len(dataset)
        ),
        "hybrid_pipeline_seconds": (
            knn_elapsed + gru_elapsed + fusion_elapsed
        )
    }

    timing_df = pd.DataFrame([timing])

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = (
        REPORT_DIR / "hybrid_test_results.csv"
    )

    timing_path = (
        REPORT_DIR / "hybrid_test_timing.csv"
    )

    report_path = (
        REPORT_DIR / "hybrid_test_report.md"
    )

    contribution_csv_path = (
        REPORT_DIR / "gru_contribution_analysis.csv"
    )

    contribution_report_path = (
        REPORT_DIR / "gru_contribution_analysis.md"
    )

    results.to_csv(
        results_path,
        index=False
    )

    contribution_details.to_csv(
        contribution_csv_path,
        index=False
    )

    timing_df.to_csv(
        timing_path,
        index=False
    )

    total_elapsed = time.perf_counter() - total_start

    report = [
        "# SessionSense - Frozen Hybrid Test Evaluation",
        "",
        "## Frozen configuration",
        "",
        f"- Candidate depth: {CANDIDATE_DEPTH}",
        f"- KNN weight: {KNN_WEIGHT}",
        f"- GRU weight: {GRU_WEIGHT}",
        f"- RRF constant: {RRF_K}",
        f"- Final recommendations: 20",
        f"- Test examples: {len(dataset):,}",
        "",
        "## Test metrics",
        "",
        results.to_markdown(index=False),
        "",
        "## Inference pipeline timing",
        "",
        timing_df.to_markdown(index=False),
        "",
        "## Recall comparison",
        "",
        f"- Item-KNN Recall@20: {baseline_recall:.6f}",
        f"- Hybrid Recall@20: {hybrid_recall:.6f}",
        f"- Relative change: {improvement:+.2f}%",
        "",
        "## Methodology",
        "",
        "The hybrid configuration was selected using validation data "
        "and frozen before this test evaluation.",
        "",
        "No test-set tuning was performed.",
        "",
        "The timing figures represent offline candidate-generation "
        "and fusion measurements on the local evaluation machine. "
        "They are not production API latency measurements.",
        ""
    ]

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

        # --------------------------------------------------------
    # SAVE GRU CONTRIBUTION REPORT
    # --------------------------------------------------------

    contribution_report = [
        "# SessionSense - GRU4Rec Contribution Analysis",
        "",
        "## Evaluation configuration",
        "",
        f"- Test examples: {len(dataset):,}",
        f"- Candidate depth: {CANDIDATE_DEPTH}",
        f"- KNN weight: {KNN_WEIGHT}",
        f"- GRU weight: {GRU_WEIGHT}",
        f"- RRF constant: {RRF_K}",
        f"- Final recommendation count: 20",
        "",
        "## Recommendation contribution",
        "",
        f"- Examples with at least one GRU-only recommendation: "
        f"{contribution_summary['examples_with_gru_only_recommendations']:,}",
        "",
        f"- GRU-only recommendation example rate: "
        f"{contribution_summary['gru_only_recommendation_example_rate']:.2%}",
        "",
        f"- Total GRU-only recommendations in final top 20: "
        f"{contribution_summary['total_gru_only_recommendations']:,}",
        "",
        f"- Average GRU-only recommendations per example: "
        f"{contribution_summary['average_gru_only_recommendations_per_example']:.4f}",
        "",
        f"- Examples with any GRU candidate in final top 20: "
        f"{contribution_summary['examples_with_any_gru_candidate_in_hybrid_top20']:,}",
        "",
        f"- Shared recommendations across both candidate lists: "
        f"{contribution_summary['total_shared_recommendations']:,}",
        "",
        "## Next-item prediction success",
        "",
        f"- Item-KNN hits@20: {contribution_summary['knn_hits_at20']:,}",
        f"- GRU4Rec hits@20: {contribution_summary['gru_hits_at20']:,}",
        f"- Hybrid hits@20: {contribution_summary['hybrid_hits_at20']:,}",
        "",
        f"- Both standalone models succeeded: "
        f"{contribution_summary['both_knn_and_gru_success']:,}",
        "",
        f"- KNN-only successes: "
        f"{contribution_summary['knn_only_success']:,}",
        "",
        f"- GRU-only successes: "
        f"{contribution_summary['gru_only_success']:,}",
        "",
        f"- Neither standalone model succeeded: "
        f"{contribution_summary['neither_model_success']:,}",
        "",
        "## Hybrid rescue analysis",
        "",
        f"- Examples where hybrid succeeded but KNN top 20 failed: "
        f"{contribution_summary['hybrid_rescued_examples_vs_knn']:,}",
        "",
        f"- Hybrid rescue rate: "
        f"{contribution_summary['hybrid_rescue_rate']:.2%}",
        "",
        f"- KNN successes not retained by hybrid: "
        f"{contribution_summary['hybrid_lost_knn_successes']:,}",
        "",
        "## Interpretation",
        "",
        "A GRU-only recommendation is an item present in the GRU "
        "candidate list but absent from the Item-KNN candidate list, "
        "which appears in the final hybrid top 20.",
        "",
        "Shared recommendations are present in both candidate lists. "
        "They receive contributions from both models in RRF fusion.",
        "",
        "A hybrid rescue is a test example where the hybrid ranks the "
        "correct next item in its top 20, while standalone Item-KNN "
        "does not.",
        "",
        "These measurements describe the frozen test evaluation. "
        "They were not used to tune the model.",
        ""
    ]

    contribution_report_path.write_text(
        "\n".join(contribution_report),
        encoding="utf-8"
    )

    print("\n" + "=" * 68)
    print("TIMING SUMMARY")
    print("=" * 68)

    print(timing_df.to_string(index=False))

    print(f"\nTotal evaluation time: {total_elapsed:.2f}s")

    print("\nReports saved:")
    print(results_path)
    print(timing_path)
    print(report_path)

    print("\nFrozen hybrid test evaluation completed.")

    print(contribution_csv_path)
    print(contribution_report_path)


if __name__ == "__main__":
    main()
