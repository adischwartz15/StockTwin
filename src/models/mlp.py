from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multi-Layer Perceptron for sequence classification.

    The input window (seq_len × num_features) is flattened into a
    1-D vector before being fed through the dense layers.
    """

    def __init__(
        self,
        seq_len: int,
        num_features: int,
        hidden_size: int = 128,
        num_layers: int = 3,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        input_dim = seq_len * num_features

        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers += [
                nn.Linear(in_dim, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = hidden_size

        layers.append(nn.Linear(hidden_size, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        x = x.flatten(start_dim=1)          # (batch, seq_len * num_features)
        return self.net(x)                   # (batch, num_classes)
