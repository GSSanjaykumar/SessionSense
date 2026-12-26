
import json
import pandas as pd

from src.data.gru_dataset import SessionDataset
from src.data.sasrec_dataset import SASRecDataset


# Load test data
df = pd.read_csv("data/processed/sessions_split.csv")

raw_sequences = df.loc[
    df["split"] == "test",
    "item_sequence"
].tolist()

with open("data/processed/item_vocab.json", "r") as f:
    vocab = json.load(f)

item_to_idx = vocab["item_to_idx"]

# Existing dataset implementations
gru_dataset = SessionDataset(raw_sequences, vocab)

sasrec_dataset = SASRecDataset(
    [str(sequence).split() for sequence in raw_sequences],
    vocab
)

# Reproduce benchmark logic, matching both datasets
benchmark_counts = []

for sequence in raw_sequences:

    original_items = list(map(int, str(sequence).split()))

    encoded_items = [
        item_to_idx.get(str(item), 1)
        for item in original_items
    ]

    seen_encoded = set()
    count = 0

    for position, target_encoded in enumerate(encoded_items):

        if (
            position > 0
            and target_encoded not in seen_encoded
            and target_encoded != 1
        ):
            count += 1

        seen_encoded.add(target_encoded)

    benchmark_counts.append(count)


# Count existing GRU samples per session
gru_counts = [0] * len(raw_sequences)

for session_idx, position in gru_dataset.samples:
    gru_counts[session_idx] += 1


# Compare
print("=" * 60)
print("DATASET COUNT DIAGNOSTIC")
print("=" * 60)

print("GRU dataset:", len(gru_dataset))
print("SASRec dataset:", len(sasrec_dataset))
print("Benchmark logic:", sum(benchmark_counts))

mismatches = []

for i, (gru_count, benchmark_count) in enumerate(
    zip(gru_counts, benchmark_counts)
):
    if gru_count != benchmark_count:
        mismatches.append({
            "session_index": i,
            "gru_count": gru_count,
            "benchmark_count": benchmark_count,
            "sequence": raw_sequences[i]
        })

print("\nMismatched sessions:", len(mismatches))

if mismatches:
    print("\nFirst 10 mismatches:")
    for item in mismatches[:10]:
        print(item)
else:
    print("All per-session counts match.")

print("\nTotal benchmark examples:", sum(benchmark_counts))
print("Total GRU examples:", sum(gru_counts))
