
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

FILES = {
    "Popularity": REPORTS / "popularity_fair_results.csv",
    "Item-KNN": REPORTS / "item_knn_results.csv",
    "GRU4Rec": REPORTS / "gru4rec_validation_results.csv",
    "SASRec": REPORTS / "sasrec_validation_results.csv",
}

OUTPUT_CSV = REPORTS / "model_comparison_validation.csv"
OUTPUT_MD = REPORTS / "model_comparison_validation.md"


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def find_value(row, *keys):
    """Find a CSV value without depending on capitalization."""
    normalized = {key.lower(): value for key, value in row.items()}

    for key in keys:
        value = normalized.get(key.lower())
        if value not in (None, ""):
            return value

    return ""


def get_validation_row(path):
    rows = read_csv(path)

    for row in rows:
        if find_value(row, "split").lower() == "validation":
            return row

    # GRU4Rec and SASRec files contain one validation row.
    if len(rows) == 1:
        return rows[0]

    raise ValueError(f"No validation row found in {path}")


def build_model_record(model_name, path):
    row = get_validation_row(path)

    record = {
        "model": model_name,
        "eligible_examples": find_value(
            row, "eligible_targets", "eligible_examples"
        ),
    }

    for metric in ("recall", "mrr", "ndcg"):
        for k in (5, 10, 20):
            record[f"{metric}@{k}"] = find_value(
                row, f"{metric}@{k}"
            )

    # These coverage measures are deliberately kept separate.
    record["target_coverage"] = find_value(row, "target_coverage")
    record["recommendation_catalogue_coverage_top20"] = find_value(
        row, "catalogue_coverage"
    )
    record["eligible_ratio"] = find_value(row, "eligible_ratio")

    record["reported_latency_ms"] = find_value(
        row, "avg_latency_ms", "inference_latency_ms"
    )

    if find_value(row, "avg_latency_ms"):
        record["latency_measurement"] = "avg_latency_ms"
    else:
        record["latency_measurement"] = "inference_latency_ms"

    return record


def main():
    records = []

    for model_name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing report: {path}")

        records.append(build_model_record(model_name, path))

    # Verify that all four models used the same validation count.
    counts = {int(record["eligible_examples"]) for record in records}

    if len(counts) != 1:
        raise ValueError(
            f"Validation example counts do not match: {counts}"
        )

    fieldnames = list(records[0].keys())

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Generate a readable Markdown report.
    columns = [
        "model",
        "recall@5",
        "recall@10",
        "recall@20",
        "mrr@20",
        "ndcg@20",
        "target_coverage",
        "recommendation_catalogue_coverage_top20",
        "reported_latency_ms",
    ]

    lines = [
        "# Model Comparison — Validation",
        "",
        f"Eligible validation examples: {counts.pop():,}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for record in records:
        values = []

        for column in columns:
            value = record.get(column, "")

            if value == "":
                values.append("—")
            elif column == "model":
                values.append(value)
            else:
                values.append(f"{float(value):.4f}")

        lines.append("| " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Evaluation notes",
        "",
        "- All models use the same 48,789 eligible validation examples.",
        "- Target coverage measures how many evaluation targets are known "
        "to the training vocabulary.",
        "- Recommendation catalogue coverage measures the fraction of "
        "catalogue items appearing in the top-20 recommendations.",
        "- These two coverage measures are different and must not be "
        "compared as if they were the same metric.",
        "- Latency measurement methods differ between the baseline/KNN "
        "evaluators and the neural-model evaluators. Treat latency values "
        "as preliminary, not as a fair speed ranking.",
        "",
        "## Model ranking by Recall@20",
        "",
    ])

    ranked = sorted(
        records,
        key=lambda record: float(record["recall@20"]),
        reverse=True,
    )

    for rank, record in enumerate(ranked, start=1):
        lines.append(
            f"{rank}. **{record['model']}** — "
            f"Recall@20: {float(record['recall@20']):.4f}"
        )

    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("\n========== VALIDATION MODEL COMPARISON ==========\n")

    print(
        f"{'Model':<12} {'R@5':>9} {'R@10':>9} "
        f"{'R@20':>9} {'MRR@20':>9} {'NDCG@20':>9}"
    )
    print("-" * 65)

    for record in ranked:
        print(
            f"{record['model']:<12}"
            f"{float(record['recall@5']):>9.4f}"
            f"{float(record['recall@10']):>9.4f}"
            f"{float(record['recall@20']):>9.4f}"
            f"{float(record['mrr@20']):>9.4f}"
            f"{float(record['ndcg@20']):>9.4f}"
        )

    print("\nAll models evaluated on:", counts if counts else "same split")
    print("\nSaved reports:")
    print(OUTPUT_CSV)
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
