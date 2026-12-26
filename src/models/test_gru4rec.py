import torch

from src.models.gru4rec import GRU4Rec


def test_gru_output_shape():
    model = GRU4Rec(num_items=10)

    sequences = torch.tensor([
        [2, 3, 0],
        [4, 5, 6]
    ])

    lengths = torch.tensor([2, 3])

    scores = model(sequences, lengths)

    assert scores.shape == (2, 10)


def test_gru_masks_padding_and_unknown_items():
    model = GRU4Rec(num_items=10)

    sequences = torch.tensor([
        [2, 3, 0],
        [4, 5, 6]
    ])

    lengths = torch.tensor([2, 3])

    scores = model(sequences, lengths)

    assert torch.isneginf(scores[:, 0]).all()
    assert torch.isneginf(scores[:, 1]).all()


def test_gru_produces_finite_valid_item_scores():
    model = GRU4Rec(num_items=10)

    sequences = torch.tensor([
        [2, 3, 0],
        [4, 5, 6]
    ])

    lengths = torch.tensor([2, 3])

    scores = model(sequences, lengths)

    assert torch.isfinite(scores[:, 2:]).all()