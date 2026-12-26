
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class SessionDataset(Dataset):

    def __init__(self, sequences, item_vocab, max_length=50):


        self.max_length = max_length
        self.sessions = []
        self.samples = []
        item_vocab = item_vocab["item_to_idx"]
        self.item_vocab = item_vocab

        # Convert original item IDs into vocabulary indices
        for sequence in sequences:
            encoded = [
                item_vocab.get(str(item), 1)
                for item in sequence.split()
            ]

            self.sessions.append(encoded)

        # Generate input-target training examples
        for session_idx, sequence in enumerate(self.sessions):

            seen = set()

            for position, target in enumerate(sequence):

                if position > 0 and target not in seen and target != 1:
                    self.samples.append((session_idx, position))

                seen.add(target)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        session_idx, position = self.samples[index]

        sequence = self.sessions[session_idx]

        input_sequence = sequence[:position][-self.max_length:]
        target = sequence[position]

        return (
            torch.tensor(input_sequence, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )



def collate_fn(batch):

    sequences, targets = zip(*batch)

    lengths = torch.tensor(
        [len(seq) for seq in sequences],
        dtype=torch.long
    )

    padded_sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0
    )

    targets = torch.stack(targets)

    return padded_sequences, lengths, targets
