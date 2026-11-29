"""Character-level LSTM language model."""

from torch import nn


class CharLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.lstm = nn.LSTM(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids, hidden=None):
        embedded = self.embedding(token_ids)
        sequence_output, hidden = self.lstm(embedded, hidden)
        logits = self.output(sequence_output)
        return logits, hidden
