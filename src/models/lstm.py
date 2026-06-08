from __future__ import annotations

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Stacked LSTM for sequence classification.

    Uses the final hidden state of the last LSTM layer.
    A small dense head maps the hidden representation to class logits.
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
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        _, (h_n, _) = self.lstm(x)    # h_n: (num_layers, batch, hidden_size)
        h_last = h_n[-1]              # top layer, shape (batch, hidden_size)
        h_last = self.dropout(h_last)
        return self.classifier(h_last)
