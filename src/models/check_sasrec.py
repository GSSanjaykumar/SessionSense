
import torch
from src.models.sasrec import SASRec

model = SASRec(
    num_items=120547,
    embedding_dim=64,
    max_length=50
)

sequences = torch.tensor([
    [0, 0, 12, 25, 48],
    [0, 15, 32, 41, 67]
])

scores = model.predict(sequences)

print("Input shape:", sequences.shape)
print("Output shape:", scores.shape)
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("PAD score:", scores[0, 0].item())
print("UNK score:", scores[0, 1].item())
