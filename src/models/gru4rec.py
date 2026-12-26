
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRU4Rec(nn.Module):

    def __init__(
        self,
        num_items,
        embedding_dim=64,
        hidden_dim=64
    ):
        super().__init__()

        # Convert item IDs into dense vectors
        self.embedding = nn.Embedding(
            num_items,
            embedding_dim,
            padding_idx=0
        )

        # Learn sequential patterns
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Predict scores for every item
        self.output = nn.Linear(hidden_dim, num_items)

    def forward(self, sequences, lengths):

        embedded = self.embedding(sequences)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.gru(packed)

        final_hidden = hidden[-1]

        scores = self.output(final_hidden)

        scores[:, :2] = float("-inf")

        return scores
