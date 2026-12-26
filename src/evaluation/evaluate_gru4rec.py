
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.gru_dataset import SessionDataset, collate_fn
from src.models.gru4rec import GRU4Rec


# ---------------- CONFIGURATION ----------------

BATCH_SIZE = 64
K_VALUES = [5, 10, 20]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULT_PATH = "reports/gru4rec_validation_results.csv"


# ---------------- LOAD DATA ----------------

print("Evaluation device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

df = pd.read_csv("data/processed/sessions_split.csv")

sequences = df.loc[
    df["split"] == "validation",
    "item_sequence"
].tolist()

with open("data/processed/item_vocab.json", "r") as f:
    vocab = json.load(f)

dataset = SessionDataset(sequences, vocab)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)

print("Validation examples:", len(dataset))


# ---------------- LOAD MODEL ----------------

checkpoint = torch.load(
    "models/gru4rec_best.pth",
    map_location=DEVICE,
    weights_only=True
)

model = GRU4Rec(
    num_items=checkpoint["num_items"],
    embedding_dim=checkpoint["embedding_dim"],
    hidden_dim=checkpoint["hidden_dim"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded GRU4Rec checkpoint.")


# ---------------- METRIC STORAGE ----------------

metrics = {
    k: {
        "hits": 0,
        "mrr": 0.0,
        "ndcg": 0.0
    }
    for k in K_VALUES
}

eligible = 0
recommended_items = set()


# ---------------- EVALUATION ----------------

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

with torch.no_grad():

    for inputs, lengths, targets in loader:

        inputs = inputs.to(DEVICE, non_blocking=True)
        lengths = lengths.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        scores = model(inputs, lengths)

        # Exclude padding and unknown tokens
        scores[:, :2] = float("-inf")

        # Exclude all items already present in each history
        scores.scatter_(
            dim=1,
            index=inputs,
            value=float("-inf")
        )

        top_items = torch.topk(
            scores,
            k=max(K_VALUES),
            dim=1
        ).indices

        matches = top_items.eq(targets.unsqueeze(1))
        found = matches.any(dim=1)
        ranks = matches.float().argmax(dim=1) + 1

        eligible += targets.size(0)

        for k in K_VALUES:

            hit = found & (ranks <= k)

            metrics[k]["hits"] += hit.sum().item()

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

            metrics[k]["mrr"] += reciprocal_rank.sum().item()
            metrics[k]["ndcg"] += discounted_gain.sum().item()

        recommended_items.update(
            top_items.cpu().flatten().tolist()
        )

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time

latency_ms = elapsed * 1000 / eligible

num_items = checkpoint["num_items"]
coverage = len(recommended_items) / (num_items - 2)


# ---------------- RESULTS ----------------

results = {
    "model": "GRU4Rec",
    "eligible_examples": eligible,
    "inference_latency_ms": latency_ms,
    "catalogue_coverage": coverage
}

print("\n========== GRU4Rec VALIDATION RESULTS ==========")
print("Eligible examples:", eligible)

for k in K_VALUES:

    recall = metrics[k]["hits"] / eligible
    mrr = metrics[k]["mrr"] / eligible
    ndcg = metrics[k]["ndcg"] / eligible

    results[f"Recall@{k}"] = recall
    results[f"MRR@{k}"] = mrr
    results[f"NDCG@{k}"] = ndcg

    print(f"\nRecall@{k}: {recall:.4f}")
    print(f"MRR@{k}:    {mrr:.4f}")
    print(f"NDCG@{k}:   {ndcg:.4f}")

print(f"\nInference latency: {latency_ms:.4f} ms/example")
print(f"Catalogue coverage: {coverage:.4f}")
print(f"Total evaluation time: {elapsed:.2f}s")


# ---------------- SAVE RESULTS ----------------

pd.DataFrame([results]).to_csv(
    RESULT_PATH,
    index=False
)

print("\nResults saved to:", RESULT_PATH)
