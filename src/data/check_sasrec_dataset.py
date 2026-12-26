
import json
import pandas as pd

from torch.utils.data import DataLoader

from src.data.sasrec_dataset import (
    SASRecDataset,
    collate_fn
)


# Load vocabulary
with open("data/processed/item_vocab.json") as f:
    vocab = json.load(f)

# Load training sessions
df = pd.read_csv("data/processed/sessions_split.csv")

train_df = df[df["split"] == "train"]

sequences = [
    str(seq).split()
    for seq in train_df["item_sequence"]
]

# Create dataset
dataset = SASRecDataset(
    sequences,
    vocab,
    max_length=50
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

inputs, targets = next(iter(loader))

violations = sum(
    target in sequence
    for sequence, target in dataset.samples
)

print("Target-history violations:", violations)

print("Dataset samples:", len(dataset))
print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)
print("Input sequences:\n", inputs)
print("Targets:\n", targets)
print("Padding count:", (inputs == 0).sum().item())
