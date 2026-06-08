from __future__ import annotations

import torch
import torch.nn as nn


class VanillaRNN(nn.Module):
    """
    Vanilla (Elman) RNN for sequence classification.

    The last hidden state is used as the sequence representation.
    Included as a baseline to highlight the vanishing-gradient problem
    relative to LSTM/GRU on financial time-series.
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            nonlinearity="tanh",
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        _, h_n = self.rnn(x)          # h_n: (num_layers, batch, hidden_size)
        h_last = h_n[-1]              # take the top layer's hidden state
        h_last = self.dropout(h_last)
        return self.classifier(h_last)
