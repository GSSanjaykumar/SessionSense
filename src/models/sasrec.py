
import torch
import torch.nn as nn


class SASRec(nn.Module):

    def __init__(
        self,
        num_items,
        embedding_dim=64,
        max_length=50
    ):
        super().__init__()

        # Embeddings
        self.item_embedding = nn.Embedding(
            num_items,
            embedding_dim,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embedding_dim
        )

        self.max_length = max_length

        # Multi-head self-attention
        self.num_heads = 2

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=self.num_heads,
            batch_first=True
        )

        self.attention_norm = nn.LayerNorm(embedding_dim)

        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )

        self.ffn_norm = nn.LayerNorm(embedding_dim)

        # Next-item prediction
        self.output = nn.Linear(embedding_dim, num_items)


    def causal_attention(self, x, sequences):

        seq_length = x.size(1)

        causal_mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        padding_mask = sequences == 0

        attended, _ = self.attention(
            x, x, x,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        x = self.attention_norm(x + attended)
        x = x.masked_fill(
            (sequences == 0).unsqueeze(-1),
            0.0
        )

        return x


    def forward(self, sequences):

        batch_size, seq_length = sequences.shape

        positions = torch.arange(
            seq_length,
            device=sequences.device
        ).unsqueeze(0).expand(batch_size, -1)

        item_emb = self.item_embedding(sequences)
        position_emb = self.position_embedding(positions)

        x = item_emb + position_emb

        x = self.causal_attention(x, sequences)

        ff_output = self.feed_forward(x)

        x = self.ffn_norm(x + ff_output)

        x = x.masked_fill(
            (sequences == 0).unsqueeze(-1),
            0.0
        )

        return x


    def predict(self, sequences):

            x = self.forward(sequences)

            lengths = (sequences != 0).sum(dim=1)

            last_indices = lengths - 1

            batch_indices = torch.arange(
                sequences.size(0),
                device=sequences.device
            )

            final_hidden = x[batch_indices, last_indices]

            scores = self.output(final_hidden)

            scores[:, :2] = float("-inf")

            return scores
