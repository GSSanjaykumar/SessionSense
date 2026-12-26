
import pandas as pd
import json

from torch.utils.data import DataLoader
from src.data.gru_dataset import SessionDataset, collate_fn

# Load training sessions
df = pd.read_csv("data/processed/sessions_split.csv")
train_df = df[df["split"] == "train"]

# Load vocabulary
with open("data/processed/item_vocab.json") as f:
    item_vocab = json.load(f)

# Create Dataset
dataset = SessionDataset(
    train_df["item_sequence"].tolist(),
    item_vocab
)

# Create DataLoader
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

# Inspect one batch
inputs, lengths, targets = next(iter(loader))

print("Input shape:", inputs.shape)
print("Sequence lengths:", lengths)
print("Targets shape:", targets.shape)
