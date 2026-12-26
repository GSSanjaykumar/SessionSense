import pandas as pd
import json
from torch.utils.data import DataLoader

from src.data.gru_dataset import SessionDataset, collate_fn
from src.models.gru4rec import GRU4Rec

df = pd.read_csv("data/processed/sessions_split.csv")
train = df[df["split"] == "train"]

with open("data/processed/item_vocab.json") as f:
    vocab = json.load(f)

dataset = SessionDataset(train["item_sequence"].tolist(), vocab)
loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)

inputs, lengths, targets = next(iter(loader))

model = GRU4Rec(vocab["num_items"])
scores = model(inputs, lengths)

print("Input:", inputs.shape)
print("Scores:", scores.shape)
print("Targets:", targets.shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))