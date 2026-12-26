
import os
import time
import json
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.data.gru_dataset import SessionDataset, collate_fn
from src.models.gru4rec import GRU4Rec


# -------------------------------
# 1. Configuration
# -------------------------------

BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------------------
# 2. Load data
# -------------------------------

df = pd.read_csv("data/processed/sessions_split.csv")

train_sequences = df.loc[
    df["split"] == "train", "item_sequence"
].tolist()

val_sequences = df.loc[
    df["split"] == "validation", "item_sequence"
].tolist()

with open("data/processed/item_vocab.json") as f:
    vocab = json.load(f)

num_items = vocab["num_items"]


# -------------------------------
# 3. Create datasets
# -------------------------------

train_dataset = SessionDataset(train_sequences, vocab)
val_dataset = SessionDataset(val_sequences, vocab)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=(DEVICE.type == "cuda")
)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))


# -------------------------------
# 4. Create model
# -------------------------------

model = GRU4Rec(num_items=num_items).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------------------
# 5. Training and validation
# -------------------------------

best_val_loss = float("inf")

os.makedirs("models", exist_ok=True)

for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()

    train_loss = 0.0

    for inputs, lengths, targets in train_loader:

        inputs = inputs.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        scores = model(inputs, lengths)

        loss = criterion(scores, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        train_loss += loss.item() * len(targets)

    train_loss /= len(train_dataset)

    # Validation
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for inputs, lengths, targets in val_loader:

            inputs = inputs.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            scores = model(inputs, lengths)

            loss = criterion(scores, targets)

            val_loss += loss.item() * len(targets)

    val_loss /= len(val_dataset)

    elapsed = time.time() - start_time

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Time: {elapsed:.1f}s"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "num_items": num_items,
                "embedding_dim": 64,
                "hidden_dim": 64
            },
            "models/gru4rec_best.pth"
        )

        print("Best model saved!")


print("\nTraining completed.")
print("Best validation loss:", round(best_val_loss, 4))
