from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)            # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """
    Small Transformer Encoder for sequence classification.

    Architecture:
        Linear projection → Positional Encoding
        → N × TransformerEncoderLayer
        → CLS-token pooling (mean over sequence)
        → Classification head

    Using mean pooling over the sequence instead of a CLS token
    is slightly more robust for small datasets.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        num_classes: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # d_model must be divisible by num_heads
        if d_model % num_heads != 0:
            d_model = (d_model // num_heads) * num_heads
            if d_model == 0:
                d_model = num_heads

        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,      # Pre-LayerNorm (more stable training)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        x = self.input_proj(x)    # → (batch, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)       # → (batch, seq_len, d_model)
        x = x.mean(dim=1)         # mean-pool over time → (batch, d_model)
        return self.classifier(x)
