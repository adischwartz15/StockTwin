from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """
    1-D Convolutional Network for time-series classification.

    Architecture:
        Conv1d (k=3) → ReLU → Conv1d (k=3) → ReLU → GlobalAvgPool → FC
    Multiple scales of convolution capture short- and medium-range patterns.
    """

    def __init__(
        self,
        seq_len: int,
        num_features: int,
        hidden_size: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.conv_block = nn.Sequential(
            # First conv: local pattern detection
            nn.Conv1d(num_features, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Second conv: compound patterns
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Third conv: high-level representation
            nn.Conv1d(hidden_size, hidden_size * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Global average pooling collapses the time dimension
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        x = x.permute(0, 2, 1)          # → (batch, num_features, seq_len)
        x = self.conv_block(x)           # → (batch, hidden_size*2, seq_len)
        x = self.gap(x).squeeze(-1)      # → (batch, hidden_size*2)
        return self.classifier(x)        # → (batch, num_classes)
