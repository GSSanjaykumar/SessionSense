import torch
import pytest

from src.data.sasrec_dataset import SASRecDataset, collate_fn


@pytest.fixture
def item_vocab():
    return {
        "item_to_idx": {
            "10": 2,
            "20": 3,
            "30": 4,
            "40": 5
        }
    }


def test_dataset_generates_first_occurrence_targets(item_vocab):
    dataset = SASRecDataset(
        [["10", "20", "30"], ["10", "20"]],
        item_vocab
    )

    assert len(dataset) == 3


def test_dataset_returns_correct_history_and_target(item_vocab):
    dataset = SASRecDataset(
        [["10", "20", "30"]],
        item_vocab
    )

    inputs, target = dataset[1]

    assert torch.equal(inputs, torch.tensor([2, 3]))
    assert target.item() == 4


def test_dataset_respects_max_length(item_vocab):
    dataset = SASRecDataset(
        [["10", "20", "30", "40"]],
        item_vocab,
        max_length=2
    )

    inputs, target = dataset[2]

    assert inputs.tolist() == [3, 4]
    assert target.item() == 5


def test_collate_fn_pads_sequences(item_vocab):
    dataset = SASRecDataset(
        [["10", "20", "30"]],
        item_vocab
    )

    batch = [dataset[0], dataset[1]]

    inputs, targets = collate_fn(batch)

    assert inputs.shape == (2, 2)
    assert inputs.tolist() == [[2, 0], [2, 3]]
    assert targets.tolist() == [3, 4]