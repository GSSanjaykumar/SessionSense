
import json
import time
from pathlib import Path
from itertools import combinations

import joblib
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.gru_dataset import SessionDataset
from src.data.sasrec_dataset import SASRecDataset
from src.models.gru4rec import GRU4Rec
from src.models.sasrec import SASRec


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/sessions_split.csv"
VOCAB_PATH = ROOT / "data/processed/item_vocab.json"

GRU_PATH = ROOT / "models/gru4rec_best.pth"
SASREC_PATH = ROOT / "models/sasrec_best.pth"
KNN_PATH = ROOT / "models/item_knn.pkl"

REPORT_DIR = ROOT / "reports"

MAX_LENGTH = 50
TOP_K = 20
BATCH_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_NAMES = ["Item-KNN", "GRU4Rec", "SASRec"]


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    print("\n[1/6] Loading test data and vocabulary...")

    df = pd.read_csv(DATA_PATH)

    test_sequences = df.loc[
        df["split"] == "test",
        "item_sequence"
    ].tolist()

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    item_to_idx = vocab["item_to_idx"]

    # Canonical example generation using GRU dataset.
    gru_dataset = SessionDataset(
        test_sequences,
        vocab,
        max_length=MAX_LENGTH
    )

    # Independent verification using SASRec dataset.
    sasrec_sequences = [
        str(sequence).split()
        for sequence in test_sequences
    ]

    sasrec_dataset = SASRecDataset(
        sasrec_sequences,
        vocab,
        max_length=MAX_LENGTH
    )

    if len(gru_dataset) != len(sasrec_dataset):
        raise ValueError(
            "GRU and SASRec example counts differ: "
            f"{len(gru_dataset)} vs {len(sasrec_dataset)}"
        )

    if len(gru_dataset.samples) != len(sasrec_dataset.samples):
        raise ValueError("Dataset sample counts differ.")

    # Verify each example has the same session and position.
    for index, (gru_sample, sasrec_sample) in enumerate(
        zip(gru_dataset.samples, sasrec_dataset.samples)
    ):

        session_idx, position = gru_sample
        sasrec_history, sasrec_target = sasrec_sample

        encoded_session = gru_dataset.sessions[session_idx]

        expected_history = encoded_session[:position][-MAX_LENGTH:]
        expected_target = encoded_session[position]

        if expected_history != sasrec_history:
            raise ValueError(
                f"History mismatch at sample {index}"
            )

        if expected_target != sasrec_target:
            raise ValueError(
                f"Target mismatch at sample {index}"
            )

    print("Test sessions:", len(test_sequences))
    print("GRU examples:", len(gru_dataset))
    print("SASRec examples:", len(sasrec_dataset))
    print("Dataset alignment: VERIFIED")

    return (
        test_sequences,
        vocab,
        item_to_idx,
        gru_dataset
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_models(num_items):

    print("\n[2/6] Loading trained models...")

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Item-KNN
    knn_model = joblib.load(KNN_PATH)

    print("Item-KNN loaded.")

    # GRU4Rec
    gru_checkpoint = torch.load(
        GRU_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    gru_model = GRU4Rec(
        num_items=gru_checkpoint["num_items"],
        embedding_dim=gru_checkpoint["embedding_dim"],
        hidden_dim=gru_checkpoint["hidden_dim"]
    ).to(DEVICE)

    gru_model.load_state_dict(
        gru_checkpoint["model_state_dict"]
    )

    gru_model.eval()

    print("GRU4Rec loaded.")

    # SASRec
    sasrec_model = SASRec(
        num_items=num_items,
        embedding_dim=64,
        max_length=MAX_LENGTH
    ).to(DEVICE)

    sasrec_checkpoint = torch.load(
        SASREC_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    sasrec_model.load_state_dict(
        sasrec_checkpoint["model_state_dict"]
    )

    sasrec_model.eval()

    print("SASRec loaded.")

    return knn_model, gru_model, sasrec_model


# ============================================================
# RECOMMENDATION HELPERS
# ============================================================

def get_knn_recommendations(
    model,
    history,
    item_to_idx
):

    raw_recommendations = model.recommend(
        history,
        k=TOP_K
    )

    # Convert original item IDs to vocabulary indices.
    return [
        item_to_idx[str(item)]
        for item in raw_recommendations
        if str(item) in item_to_idx
    ]


def mask_seen_items(scores, full_histories):

    # Exclude PAD and UNK.
    scores[:, :2] = float("-inf")

    # Exclude every item in the complete history,
    # not just the latest 50 items.
    padded_full_history = pad_sequence(
        [
            torch.tensor(history, dtype=torch.long)
            for history in full_histories
        ],
        batch_first=True,
        padding_value=0
    ).to(DEVICE)

    scores.scatter_(
        dim=1,
        index=padded_full_history,
        value=float("-inf")
    )

    return scores


# ============================================================
# EVALUATION
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("SESSIONSENSE - MODEL DISAGREEMENT ANALYSIS")
    print("=" * 65)

    (
        test_sequences,
        vocab,
        item_to_idx,
        dataset
    ) = load_data()

    num_items = max(item_to_idx.values()) + 1

    knn_model, gru_model, sasrec_model = load_models(
        num_items
    )

    print("\n[3/6] Preparing canonical test examples...")

    samples = []

    for session_idx, position in dataset.samples:

        original_history = list(
            map(
                int,
                test_sequences[session_idx].split()
            )
        )[:position]

        encoded_history = dataset.sessions[session_idx][:position]

        target = dataset.sessions[session_idx][position]

        if not encoded_history:
            raise ValueError("Empty history encountered.")

        if target == 1:
            raise ValueError("Unknown target encountered.")

        samples.append({
            "session_idx": session_idx,
            "position": position,
            "original_history": original_history,
            "encoded_history": encoded_history,
            "model_history": encoded_history[-MAX_LENGTH:],
            "target": target
        })

    print("Canonical examples:", len(samples))

    print("\n[4/6] Generating recommendations...")

    records = []

    total = len(samples)

    with torch.inference_mode():

        for start in range(0, total, BATCH_SIZE):

            batch = samples[start:start + BATCH_SIZE]

            original_histories = [
                sample["original_history"]
                for sample in batch
            ]

            encoded_histories = [
                sample["encoded_history"]
                for sample in batch
            ]

            model_histories = [
                sample["model_history"]
                for sample in batch
            ]

            targets = torch.tensor(
                [sample["target"] for sample in batch],
                dtype=torch.long,
                device=DEVICE
            )

            # ------------------------------------------------
            # Item-KNN
            # ------------------------------------------------

            knn_predictions = []

            for history in original_histories:

                recommendations = get_knn_recommendations(
                    knn_model,
                    history,
                    item_to_idx
                )

                knn_predictions.append(recommendations)

            # ------------------------------------------------
            # Prepare neural-model input
            # ------------------------------------------------

            input_sequences = pad_sequence(
                [
                    torch.tensor(history, dtype=torch.long)
                    for history in model_histories
                ],
                batch_first=True,
                padding_value=0
            ).to(DEVICE)

            lengths = torch.tensor(
                [len(history) for history in model_histories],
                dtype=torch.long,
                device=DEVICE
            )

            # ------------------------------------------------
            # GRU4Rec
            # ------------------------------------------------

            gru_scores = gru_model(
                input_sequences,
                lengths
            )

            gru_scores = mask_seen_items(
                gru_scores,
                encoded_histories
            )

            gru_predictions = torch.topk(
                gru_scores,
                k=TOP_K,
                dim=1
            ).indices.cpu().tolist()

            # ------------------------------------------------
            # SASRec
            # ------------------------------------------------

            sasrec_scores = sasrec_model.predict(
                input_sequences
            )

            sasrec_scores = mask_seen_items(
                sasrec_scores,
                encoded_histories
            )

            sasrec_predictions = torch.topk(
                sasrec_scores,
                k=TOP_K,
                dim=1
            ).indices.cpu().tolist()

            # ------------------------------------------------
            # Store individual example results
            # ------------------------------------------------

            for i, sample in enumerate(batch):

                target = sample["target"]

                predictions = {
                    "Item-KNN": knn_predictions[i],
                    "GRU4Rec": gru_predictions[i],
                    "SASRec": sasrec_predictions[i]
                }

                hits = {
                    name: target in recs
                    for name, recs in predictions.items()
                }

                sets = {
                    name: set(recs)
                    for name, recs in predictions.items()
                }

                record = {
                    "session_idx": sample["session_idx"],
                    "position": sample["position"],
                    "history_length": len(
                        sample["original_history"]
                    ),
                    "target": target,
                    "knn_hit": int(hits["Item-KNN"]),
                    "gru_hit": int(hits["GRU4Rec"]),
                    "sasrec_hit": int(hits["SASRec"]),
                    "knn_recommendations": " ".join(
                        map(str, predictions["Item-KNN"])
                    ),
                    "gru_recommendations": " ".join(
                        map(str, predictions["GRU4Rec"])
                    ),
                    "sasrec_recommendations": " ".join(
                        map(str, predictions["SASRec"])
                    )
                }

                # Pairwise recommendation overlap.
                for model_a, model_b in combinations(
                    MODEL_NAMES, 2
                ):

                    key = (
                        model_a.lower().replace("-", "_")
                        + "_vs_"
                        + model_b.lower().replace("-", "_")
                    )

                    intersection = sets[model_a] & sets[model_b]
                    union = sets[model_a] | sets[model_b]

                    record[key + "_overlap"] = len(intersection)

                    record[key + "_jaccard"] = (
                        len(intersection) / len(union)
                        if union else 0
                    )

                # Whether each model is uniquely correct.
                record["knn_only_correct"] = int(
                    hits["Item-KNN"]
                    and not hits["GRU4Rec"]
                    and not hits["SASRec"]
                )

                record["gru_only_correct"] = int(
                    hits["GRU4Rec"]
                    and not hits["Item-KNN"]
                    and not hits["SASRec"]
                )

                record["sasrec_only_correct"] = int(
                    hits["SASRec"]
                    and not hits["Item-KNN"]
                    and not hits["GRU4Rec"]
                )

                record["all_three_correct"] = int(
                    all(hits.values())
                )

                record["none_correct"] = int(
                    not any(hits.values())
                )

                # Diagnostic union: target appears in at least
                # one model's top-20 list.
                record["union_hit"] = int(
                    any(hits.values())
                )

                records.append(record)

            processed = min(start + BATCH_SIZE, total)

            if processed % 10000 < BATCH_SIZE or processed == total:
                print(
                    f"Processed {processed:,}/{total:,}"
                )

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n[5/6] Calculating disagreement statistics...")

    results = pd.DataFrame(records)

    summary = []

    for name, column in [
        ("Item-KNN", "knn_hit"),
        ("GRU4Rec", "gru_hit"),
        ("SASRec", "sasrec_hit")
    ]:

        hits = int(results[column].sum())

        summary.append({
            "model": name,
            "hits_at_20": hits,
            "recall_at_20": hits / len(results)
        })

    summary_df = pd.DataFrame(summary)

    print("\nIndividual model performance:")

    print(
        summary_df.to_string(
            index=False,
            formatters={
                "recall_at_20": "{:.4f}".format
            }
        )
    )

    disagreement_columns = [
        "knn_only_correct",
        "gru_only_correct",
        "sasrec_only_correct",
        "all_three_correct",
        "none_correct",
        "union_hit"
    ]

    print("\nCorrect-prediction breakdown:")

    for column in disagreement_columns:

        count = int(results[column].sum())

        print(
            f"{column:<25}: "
            f"{count:>7,} "
            f"({count / len(results):.2%})"
        )

    print("\nPairwise recommendation overlap:")

    overlap_columns = [
        "item_knn_vs_gru4rec_overlap",
        "item_knn_vs_sasrec_overlap",
        "gru4rec_vs_sasrec_overlap"
    ]

    for column in overlap_columns:

        print(
            f"{column:<40}: "
            f"{results[column].mean():.2f} "
            "items per example"
        )

    jaccard_columns = [
        "item_knn_vs_gru4rec_jaccard",
        "item_knn_vs_sasrec_jaccard",
        "gru4rec_vs_sasrec_jaccard"
    ]

    print("\nAverage recommendation Jaccard similarity:")

    for column in jaccard_columns:

        print(
            f"{column:<40}: "
            f"{results[column].mean():.4f}"
        )

    union_hits = int(results["union_hit"].sum())

    print(
        "\nDiagnostic union Recall@20:",
        f"{union_hits / len(results):.4f}"
    )

    print(
        "Note: union uses up to 60 candidates, "
        "not a fair top-20 hybrid comparison."
    )

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    print("\n[6/6] Saving reports...")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    examples_path = (
        REPORT_DIR / "model_disagreement_examples.csv"
    )

    summary_path = (
        REPORT_DIR / "model_disagreement_summary.csv"
    )

    report_path = (
        REPORT_DIR / "model_disagreement_analysis.md"
    )

    results.to_csv(
        examples_path,
        index=False
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # Create Markdown report.
    lines = [
        "# SessionSense - Model Disagreement Analysis",
        "",
        f"Eligible test examples: {len(results):,}",
        "",
        "## Individual model performance",
        "",
        "| Model | Hits@20 | Recall@20 |",
        "|---|---:|---:|"
    ]

    for _, row in summary_df.iterrows():

        lines.append(
            f"| {row['model']} "
            f"| {int(row['hits_at_20']):,} "
            f"| {row['recall_at_20']:.4f} |"
        )

    lines.extend([
        "",
        "## Correct-prediction breakdown",
        "",
        "| Category | Examples | Percentage |",
        "|---|---:|---:|"
    ])

    for column in disagreement_columns:

        count = int(results[column].sum())

        lines.append(
            f"| {column} | {count:,} "
            f"| {count / len(results):.2%} |"
        )

    lines.extend([
        "",
        "## Pairwise recommendation overlap",
        "",
        "| Model pair | Mean overlap | Mean Jaccard |",
        "|---|---:|---:|"
    ])

    pairs = [
        (
            "Item-KNN vs GRU4Rec",
            "item_knn_vs_gru4rec_overlap",
            "item_knn_vs_gru4rec_jaccard"
        ),
        (
            "Item-KNN vs SASRec",
            "item_knn_vs_sasrec_overlap",
            "item_knn_vs_sasrec_jaccard"
        ),
        (
            "GRU4Rec vs SASRec",
            "gru4rec_vs_sasrec_overlap",
            "gru4rec_vs_sasrec_jaccard"
        )
    ]

    for label, overlap_col, jaccard_col in pairs:

        lines.append(
            f"| {label} "
            f"| {results[overlap_col].mean():.2f} "
            f"| {results[jaccard_col].mean():.4f} |"
        )

    lines.extend([
        "",
        "## Evaluation protocol",
        "",
        "- All models use identical eligible test prefixes.",
        "- GRU4Rec and SASRec receive the latest 50 history items.",
        "- All models exclude every previously seen item.",
        "- Item-KNN uses its original recommendation implementation.",
        "- Item-KNN IDs are mapped to vocabulary indices.",
        "- PAD and UNK are excluded from neural predictions.",
        "- The diagnostic union uses up to 60 candidates, "
        "not a top-20 hybrid.",
        "- No model was retrained or modified.",
        "",
        "## Interpretation",
        "",
        "Unique correct predictions indicate complementary "
        "strengths between models.",
        "A diagnostic union is not a production hybrid result. "
        "Any hybrid must be developed and selected on validation data.",
        ""
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    elapsed = time.perf_counter() - start_time

    print("\nAnalysis completed.")
    print("Total time:", f"{elapsed:.2f} seconds")

    print("\nSaved reports:")
    print(examples_path)
    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()

