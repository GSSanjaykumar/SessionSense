import torch

from src.models.sasrec import SASRec


def test_sasrec_forward_output_shape():
    model = SASRec(
        num_items=10,
        embedding_dim=64,
        max_length=5
    )

    sequences = torch.tensor([
        [2, 3, 4],
        [4, 5, 6]
    ])

    output = model(sequences)

    assert output.shape == (2, 3, 64)


def test_sasrec_predict_output_shape():
    model = SASRec(
        num_items=10,
        embedding_dim=64,
        max_length=5
    )

    sequences = torch.tensor([
        [2, 3, 4],
        [4, 5, 6]
    ])

    scores = model.predict(sequences)

    assert scores.shape == (2, 10)


def test_sasrec_masks_padding_and_unknown_items():
    model = SASRec(
        num_items=10,
        embedding_dim=64,
        max_length=5
    )

    sequences = torch.tensor([
        [2, 3, 4],
        [4, 5, 6]
    ])

    scores = model.predict(sequences)

    assert torch.isneginf(scores[:, 0]).all()
    assert torch.isneginf(scores[:, 1]).all()


def test_sasrec_produces_finite_valid_item_scores():
    model = SASRec(
        num_items=10,
        embedding_dim=64,
        max_length=5
    )

    sequences = torch.tensor([
        [2, 3, 4],
        [4, 5, 6]
    ])

    scores = model.predict(sequences)

    assert torch.isfinite(scores[:, 2:]).all()
