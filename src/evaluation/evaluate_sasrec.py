
import json
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.sasrec_dataset import SASRecDataset, collate_fn
from src.models.sasrec import SASRec


# ---------------- CONFIGURATION ----------------

BATCH_SIZE = 128
MAX_LENGTH = 50
EMBEDDING_DIM = 64
TOP_K = 20

DATA_PATH = "data/processed/sessions_split.csv"
VOCAB_PATH = "data/processed/item_vocab.json"
MODEL_PATH = "models/sasrec_best.pth"
RESULT_PATH = "reports/sasrec_validation_results.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- LOAD DATA ----------------

print("Evaluation device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

with open(VOCAB_PATH, "r") as f:
    item_vocab = json.load(f)

num_items = max(item_vocab["item_to_idx"].values()) + 1

df = pd.read_csv(DATA_PATH)

val_sequences = [
    str(value).split()
    for value in df.loc[
        df["split"] == "validation",
        "item_sequence"
    ]
]

dataset = SASRecDataset(
    val_sequences,
    item_vocab,
    max_length=MAX_LENGTH
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)

print("Validation examples:", len(dataset))
print("Catalogue size:", num_items)


# ---------------- LOAD MODEL ----------------

model = SASRec(
    num_items=num_items,
    embedding_dim=EMBEDDING_DIM,
    max_length=MAX_LENGTH
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint from epoch:", checkpoint["epoch"])
print("Checkpoint validation loss:", checkpoint["val_loss"])


# ---------------- EVALUATION ----------------

ks = [5, 10, 20]

hits = {k: 0 for k in ks}
mrr = {k: 0.0 for k in ks}
ndcg = {k: 0.0 for k in ks}

recommended_items = set()
total_examples = 0

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

with torch.no_grad():

    for sequences, targets in loader:

        sequences = sequences.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        # Score every item in the catalogue
        scores = model.predict(sequences)

        # Exclude items already present in the input history
        scores.scatter_(
            dim=1,
            index=sequences,
            value=float("-inf")
        )

        # Get the 20 highest-scoring unseen items
        top_items = torch.topk(
            scores,
            k=TOP_K,
            dim=1
        ).indices

        matches = top_items.eq(targets.unsqueeze(1))

        found = matches.any(dim=1)

        ranks = matches.float().argmax(dim=1) + 1

        total_examples += targets.size(0)

        for k in ks:

            hit = found & (ranks <= k)

            hits[k] += hit.sum().item()

            reciprocal_rank = torch.where(
                hit,
                1.0 / ranks.float(),
                torch.zeros_like(ranks, dtype=torch.float)
            )

            discounted_gain = torch.where(
                hit,
                1.0 / torch.log2(ranks.float() + 1),
                torch.zeros_like(ranks, dtype=torch.float)
            )

            mrr[k] += reciprocal_rank.sum().item()
            ndcg[k] += discounted_gain.sum().item()

        recommended_items.update(
            top_items.cpu().flatten().tolist()
        )

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time

latency_ms = (elapsed * 1000) / total_examples
coverage = len(recommended_items) / (num_items - 2)


# ---------------- RESULTS ----------------

results = {
    "model": "SASRec",
    "eligible_examples": total_examples,
    "inference_latency_ms": latency_ms,
    "catalogue_coverage": coverage
}

print("\n========== SASRec VALIDATION RESULTS ==========")

print("Eligible examples:", total_examples)

for k in ks:

    recall = hits[k] / total_examples
    mean_rr = mrr[k] / total_examples
    mean_ndcg = ndcg[k] / total_examples

    results[f"Recall@{k}"] = recall
    results[f"MRR@{k}"] = mean_rr
    results[f"NDCG@{k}"] = mean_ndcg

    print(f"\nRecall@{k}: {recall:.4f}")
    print(f"MRR@{k}:    {mean_rr:.4f}")
    print(f"NDCG@{k}:   {mean_ndcg:.4f}")

print(f"\nInference latency: {latency_ms:.4f} ms/example")
print(f"Catalogue coverage: {coverage:.4f}")
print(f"Total evaluation time: {elapsed:.2f}s")


# ---------------- SAVE RESULTS ----------------

pd.DataFrame([results]).to_csv(
    RESULT_PATH,
    index=False
)

print("\nResults saved to:", RESULT_PATH)
