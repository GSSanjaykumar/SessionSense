
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.sasrec_dataset import SASRecDataset, collate_fn
from src.models.sasrec import SASRec


# ---------------- CONFIGURATION ----------------

SEED = 42
BATCH_SIZE = 128
EPOCHS = 8
LEARNING_RATE = 0.001
NUM_NEGATIVES = 100
MAX_LENGTH = 50
EMBEDDING_DIM = 64

DATA_PATH = "data/processed/sessions_split.csv"
VOCAB_PATH = "data/processed/item_vocab.json"
MODEL_PATH = "models/sasrec_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------- LOAD DATA ----------------

print("Training device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

with open(VOCAB_PATH, "r") as f:
    item_vocab = json.load(f)

item_to_idx = item_vocab["item_to_idx"]
num_items = max(item_to_idx.values()) + 1

df = pd.read_csv(DATA_PATH)

train_sequences = [
    str(value).split()
    for value in df.loc[df["split"] == "train", "item_sequence"]
]

val_sequences = [
    str(value).split()
    for value in df.loc[df["split"] == "validation", "item_sequence"]
]

train_dataset = SASRecDataset(
    train_sequences,
    item_vocab,
    max_length=MAX_LENGTH
)

val_dataset = SASRecDataset(
    val_sequences,
    item_vocab,
    max_length=MAX_LENGTH
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=torch.cuda.is_available()
)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))
print("Number of items:", num_items)


# ---------------- MODEL ----------------

model = SASRec(
    num_items=num_items,
    embedding_dim=EMBEDDING_DIM,
    max_length=MAX_LENGTH
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()

print("Model parameters:", sum(p.numel() for p in model.parameters()))


# ---------------- GET FINAL HIDDEN STATE ----------------

def get_final_hidden(sequences):
    lengths = (sequences != 0).sum(dim=1)

    hidden_states = model(sequences)

    batch_indices = torch.arange(
        sequences.size(0),
        device=sequences.device
    )

    final_indices = lengths - 1

    return hidden_states[batch_indices, final_indices]


# ---------------- SAMPLE NEGATIVE ITEMS ----------------

def sample_negatives(sequences, targets, num_negatives):
    batch_size = targets.size(0)

    negatives = torch.randint(
        low=2,
        high=num_items,
        size=(batch_size, num_negatives),
        device=DEVICE
    )

    # Reject the correct target and items already in the history.
    while True:
        invalid = negatives == targets.unsqueeze(1)

        seen_in_history = (
            negatives.unsqueeze(2) == sequences.unsqueeze(1)
        ).any(dim=2)

        invalid = invalid | seen_in_history

        if not invalid.any():
            break

        replacements = torch.randint(
            low=2,
            high=num_items,
            size=(int(invalid.sum().item()),),
            device=DEVICE
        )

        negatives[invalid] = replacements

    return negatives


# ---------------- CALCULATE SAMPLED SCORES ----------------

def calculate_sampled_logits(hidden, targets, negatives):
    positive_weights = model.output.weight[targets]
    positive_bias = model.output.bias[targets]

    positive_scores = (
        hidden * positive_weights
    ).sum(dim=1, keepdim=True) + positive_bias.unsqueeze(1)

    negative_weights = model.output.weight[negatives]
    negative_bias = model.output.bias[negatives]

    negative_scores = (
        hidden.unsqueeze(1) * negative_weights
    ).sum(dim=2) + negative_bias

    return torch.cat(
        [positive_scores, negative_scores],
        dim=1
    )


# ---------------- TRAIN ONE EPOCH ----------------

def train_one_epoch():
    model.train()

    total_loss = 0.0
    total_examples = 0

    for sequences, targets in train_loader:

        sequences = sequences.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        negatives = sample_negatives(
            sequences,
            targets,
            NUM_NEGATIVES
        )

        optimizer.zero_grad(set_to_none=True)

        hidden = get_final_hidden(sequences)

        logits = calculate_sampled_logits(
            hidden,
            targets,
            negatives
        )

        # Candidate 0 is always the correct next item.
        labels = torch.zeros(
            targets.size(0),
            dtype=torch.long,
            device=DEVICE
        )

        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        total_examples += targets.size(0)

    return total_loss / total_examples


# ---------------- VALIDATE ----------------

def validate():
    model.eval()

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for sequences, targets in val_loader:

            sequences = sequences.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            negatives = sample_negatives(
                sequences,
                targets,
                NUM_NEGATIVES
            )

            hidden = get_final_hidden(sequences)

            logits = calculate_sampled_logits(
                hidden,
                targets,
                negatives
            )

            labels = torch.zeros(
                targets.size(0),
                dtype=torch.long,
                device=DEVICE
            )

            loss = criterion(logits, labels)

            total_loss += loss.item() * targets.size(0)
            total_examples += targets.size(0)

    return total_loss / total_examples


# ---------------- TRAINING LOOP ----------------

best_val_loss = float("inf")

for epoch in range(1, EPOCHS + 1):

    start_time = time.time()

    train_loss = train_one_epoch()
    val_loss = validate()

    elapsed = time.time() - start_time

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Time: {elapsed:.1f}s"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "num_items": num_items,
                "embedding_dim": EMBEDDING_DIM,
                "max_length": MAX_LENGTH
            },
            MODEL_PATH
        )

        print("Best model saved!")

print("\nTraining completed.")
print("Best validation loss:", round(best_val_loss, 4))
print("Saved model:", MODEL_PATH)
