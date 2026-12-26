
import torch
from torch.utils.data import Dataset


class SASRecDataset(Dataset):

    def __init__(
        self,
        sequences,
        item_vocab,
        max_length=50
    ):
        self.samples = []
        self.item_vocab = item_vocab["item_to_idx"]
        self.max_length = max_length

        for sequence in sequences:

            # Convert original item IDs into vocabulary indices
            items = [
                self.item_vocab.get(str(item), 1)
                for item in sequence
            ]

            # Generate examples from the FULL session
            seen = set()

            for position, target in enumerate(items):

                if position > 0 and target not in seen and target != 1:

                    # Keep only the most recent 50 history items
                    input_sequence = items[:position][-max_length:]

                    self.samples.append(
                        (input_sequence, target)
                    )

                # Update history regardless of whether target was eligible
                seen.add(target)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sequence, target = self.samples[index]

        return (
            torch.tensor(sequence, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )


def collate_fn(batch):

    sequences, targets = zip(*batch)

    max_len = max(len(seq) for seq in sequences)

    padded_sequences = torch.zeros(
        len(sequences),
        max_len,
        dtype=torch.long
    )

    for i, sequence in enumerate(sequences):
        padded_sequences[i, :len(sequence)] = sequence

    targets = torch.stack(targets)

    return padded_sequences, targets
