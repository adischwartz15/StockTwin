from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class StockWindowDataset(Dataset):
    """
    Sliding-window Dataset for multi-ticker time-series classification.

    Each sample is a tuple (X, y) where
        X : FloatTensor  of shape (seq_len, num_features)
        y : LongTensor   scalar class label  {0=DOWN, 1=NEUTRAL, 2=UP}

    The dataset also exposes .tickers and .dates for per-sample metadata
    (used in backtesting to align predictions with calendar dates).

    Window i for a ticker with T timesteps ends at position i+seq_len-1.
    The label for that window is the label of the LAST timestep, which
    encodes future price movement AFTER that day — no look-ahead within
    the feature window.
    """

    def __init__(self, seq_len: int = 20) -> None:
        self.seq_len = seq_len
        self._X:       List[np.ndarray] = []
        self._y:       List[int]        = []
        self._tickers: List[str]        = []
        self._dates:   List            = []
        self._close:   List[float]      = []   # close price on prediction day

    # ── construction ──────────────────────────────────────────────────────

    def add_ticker(
        self,
        features: np.ndarray,    # (T, num_features)  already scaled
        labels:   np.ndarray,    # (T,)  int labels
        dates:    np.ndarray,    # (T,)  datetime-like
        close_prices: np.ndarray,  # (T,)  Adj Close
        ticker: str,
    ) -> None:
        T = len(features)
        if T < self.seq_len:
            return
        for i in range(T - self.seq_len + 1):
            end = i + self.seq_len - 1
            x   = features[i : i + self.seq_len]
            y   = labels[end]
            if np.isnan(x).any():
                continue
            self._X.append(x.astype(np.float32))
            self._y.append(int(y))
            self._tickers.append(ticker)
            self._dates.append(dates[end])
            self._close.append(float(close_prices[end]))

    def finalise(self) -> None:
        """Call after all tickers are added to convert lists → numpy arrays."""
        self._X_arr = np.stack(self._X)    # (N, seq_len, num_features)
        self._y_arr = np.array(self._y, dtype=np.int64)

    # ── Dataset interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self._X[idx]),
            torch.tensor(self._y[idx], dtype=torch.long),
        )

    # ── metadata accessors ────────────────────────────────────────────────

    @property
    def tickers(self) -> List[str]:
        return self._tickers

    @property
    def dates(self) -> List:
        return self._dates

    @property
    def close_prices(self) -> List[float]:
        return self._close

    @property
    def labels(self) -> np.ndarray:
        return np.array(self._y, dtype=np.int64)

    @property
    def num_features(self) -> int:
        return self._X[0].shape[1] if self._X else 0


# ─── factory helpers ──────────────────────────────────────────────────────────

def build_datasets(
    splits: Dict,         # output of split_and_scale()
    seq_len: int = 20,
) -> Tuple[StockWindowDataset, StockWindowDataset, StockWindowDataset]:
    """Build train / val / test datasets from the split dict."""
    datasets = {s: StockWindowDataset(seq_len) for s in ["train", "val", "test"]}

    for ticker, ticker_splits in splits.items():
        for split_name, (X, y, dates, close) in ticker_splits.items():
            datasets[split_name].add_ticker(X, y, dates, close, ticker)

    return datasets["train"], datasets["val"], datasets["test"]


def make_loader(
    dataset: StockWindowDataset,
    batch_size: int = 64,
    shuffle: bool = False,
    balanced: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader.

    When balanced=True, use WeightedRandomSampler so that each epoch
    sees approximately equal class representation (combats class imbalance).
    """
    if balanced:
        labels = dataset.labels
        class_counts = np.bincount(labels, minlength=3)
        weights = 1.0 / (class_counts[labels] + 1e-10)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights).float(),
            num_samples=len(labels),
            replacement=True,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
