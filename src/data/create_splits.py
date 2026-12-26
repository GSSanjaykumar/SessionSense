
import json
import pandas as pd
from collections import Counter
from pathlib import Path

# -----------------------------------------
# Configuration
# -----------------------------------------

INPUT_PATH = Path("data/processed/sessions.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 1. Load sessions
# -----------------------------------------

print("Loading sessions...")

df = pd.read_csv(INPUT_PATH)

df = df.sort_values(
    ["session_start", "session_id"]
).reset_index(drop=True)

# -----------------------------------------
# 2. Chronological split
# -----------------------------------------

train_cutoff = df["session_start"].quantile(0.80)
val_cutoff = df["session_start"].quantile(0.90)

df["split"] = "test"

df.loc[df["session_start"] <= train_cutoff, "split"] = "train"

df.loc[
    (df["session_start"] > train_cutoff)
    & (df["session_start"] <= val_cutoff),
    "split"
] = "validation"

print("\nChronological boundaries:")
print("Train cutoff:", pd.to_datetime(train_cutoff, unit="ms", utc=True))
print("Validation cutoff:", pd.to_datetime(val_cutoff, unit="ms", utc=True))

# -----------------------------------------
# 3. Build vocabulary from TRAIN only
# -----------------------------------------

print("\nBuilding item vocabulary...")

train_sessions = df[df["split"] == "train"]

train_items = Counter()

for sequence in train_sessions["item_sequence"]:
    train_items.update(map(int, sequence.split()))

# Reserve 0 for PAD and 1 for UNK.
item_to_idx = {
    str(item_id): index
    for index, item_id in enumerate(
        sorted(train_items.keys()),
        start=2
    )
}

vocabulary = {
    "PAD": 0,
    "UNK": 1,
    "item_to_idx": item_to_idx,
    "num_items": len(item_to_idx) + 2
}

vocab_path = OUTPUT_DIR / "item_vocab.json"

with open(vocab_path, "w") as file:
    json.dump(vocabulary, file, indent=2)

# -----------------------------------------
# 4. Check unseen items
# -----------------------------------------

print("\nChecking unseen items...")

def count_unseen_items(split_df):
    unseen = 0
    total = 0

    for sequence in split_df["item_sequence"]:
        items = list(map(int, sequence.split()))
        total += len(items)

        unseen += sum(
            str(item) not in item_to_idx
            for item in items
        )

    return unseen, total


for split_name in ["train", "validation", "test"]:
    split_df = df[df["split"] == split_name]

    unseen, total = count_unseen_items(split_df)

    print(
        f"{split_name.title()}: "
        f"{len(split_df):,} sessions | "
        f"{unseen:,}/{total:,} unseen item occurrences"
    )

# -----------------------------------------
# 5. Save split dataset
# -----------------------------------------

output_path = OUTPUT_DIR / "sessions_split.csv"

df.to_csv(output_path, index=False)

# -----------------------------------------
# 6. Summary
# -----------------------------------------

print("\n" + "=" * 55)
print("CHRONOLOGICAL SPLIT SUMMARY")
print("=" * 55)

print(df["split"].value_counts())

print("\nTotal sessions:", f"{len(df):,}")
print("Training vocabulary size:", f"{len(item_to_idx):,}")
print("Model vocabulary size:", f"{vocabulary['num_items']:,}")

print("\nSaved files:")
print(output_path)
print(vocab_path)

print("\nData splitting completed successfully.")
