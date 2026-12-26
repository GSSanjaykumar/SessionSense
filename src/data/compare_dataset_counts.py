
import json
import pandas as pd

from src.data.gru_dataset import SessionDataset
from src.data.sasrec_dataset import SASRecDataset


# Load vocabulary and split data
with open("data/processed/item_vocab.json", "r") as f:
    vocab = json.load(f)

df = pd.read_csv("data/processed/sessions_split.csv")


for split in ["train", "validation", "test"]:

    sequences = df.loc[
        df["split"] == split,
        "item_sequence"
    ].tolist()

    # GRU dataset accepts space-separated strings
    gru_dataset = SessionDataset(
        sequences,
        vocab,
        max_length=50
    )

    # SASRec dataset accepts lists of item IDs
    sasrec_dataset = SASRecDataset(
        [sequence.split() for sequence in sequences],
        vocab,
        max_length=50
    )

    print(f"\n{split.upper()}")
    print("GRU4Rec examples:", len(gru_dataset))
    print("SASRec examples: ", len(sasrec_dataset))
    print("Match:", len(gru_dataset) == len(sasrec_dataset))
