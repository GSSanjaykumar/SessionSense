
import pandas as pd
from pathlib import Path
from src.models.item_knn import ItemKNNRecommender

DATA_PATH = Path("data/processed/sessions_split.csv")

print("Loading training sessions...")
df = pd.read_csv(DATA_PATH)

train = df[df["split"] == "train"]

sequences = [
    list(map(int, sequence.split()))
    for sequence in train["item_sequence"]
]

print("Training sessions:", len(sequences))

model = ItemKNNRecommender(max_session_items=30)

print("\nStarting Item-KNN training...")
model.fit(sequences)

print("\nTraining summary")
print("-" * 40)
print("Unique items:", len(model.item_counts))
print("Co-occurring item pairs:", len(model.cooccurrence))
print("Items with learned neighbors:", len(model.similarity))

# Save the trained model.
import joblib

output_path = Path("models/item_knn.pkl")
output_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_path, compress=3)

print("\nModel saved to:", output_path)
