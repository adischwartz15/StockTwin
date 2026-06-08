from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    # Data
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "SPY"])
    start_date: str = "2018-01-01"
    end_date: str = "2024-12-31"

    # Prediction
    prediction_horizon: int = 5
    neutral_threshold: float = 0.01

    # Dataset
    seq_len: int = 20
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Training
    model_type: str = "lstm"
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 100
    dropout: float = 0.3
    weight_decay: float = 1e-4
    patience: int = 15
    grad_clip: float = 1.0

    # Model hyper-params
    hidden_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dim_feedforward: int = 256

    # Backtest
    transaction_cost: float = 0.001
    short_on_down: bool = True

    # Misc
    seed: int = 42
    device: str = "auto"


def load_config(path: str = "config.yaml") -> Config:
    """Load YAML config and return a Config dataclass."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    # Only keep keys that exist in Config
    valid_keys = Config.__dataclass_fields__.keys()
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return Config(**filtered)
