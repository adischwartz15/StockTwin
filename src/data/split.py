from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Opaque type alias for one ticker's split data
TickerSplit = Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
# keys: "train" | "val" | "test"
# value: (features_arr, labels_arr, dates_arr, close_prices_arr)


def chronological_split_dates(
    dates: pd.DatetimeIndex,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Return the two boundary dates that separate train / val / test."""
    n = len(dates)
    train_end = dates[int(n * train_ratio) - 1]
    val_end   = dates[int(n * (train_ratio + val_ratio)) - 1]
    return train_end, val_end


def split_and_scale(
    processed: Dict[str, Tuple[pd.DataFrame, pd.Series]],
    raw_data:  Dict[str, pd.DataFrame],
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    reference_ticker: str = "SPY",
) -> Tuple[TickerSplit, StandardScaler]:
    """
    Chronologically split all tickers and fit a single StandardScaler on the
    training split.

    Parameters
    ----------
    processed       {ticker: (features_df, labels_series)}
    raw_data        {ticker: OHLCV DataFrame}  — needed for close prices
    train_ratio / val_ratio  fractions summing to <1 (rest is test)
    reference_ticker  used to determine the global split dates

    Returns
    -------
    splits : {ticker: {"train"|"val"|"test": (X, y, dates, close_prices)}}
    scaler : StandardScaler fitted only on training data
    """
    # ── Determine split boundaries from reference ticker ───────────────────
    if reference_ticker not in processed:
        reference_ticker = next(iter(processed))
    ref_dates = processed[reference_ticker][0].index
    train_end, val_end = chronological_split_dates(ref_dates, train_ratio, val_ratio)
    logger.info(f"Split boundaries — train end: {train_end.date()}, "
                f"val end: {val_end.date()}")

    # ── Split each ticker by the same dates ────────────────────────────────
    splits: TickerSplit = {}
    all_train_X: List[np.ndarray] = []

    for ticker, (feat_df, lab_ser) in processed.items():
        dates = feat_df.index

        masks = {
            "train": dates <= train_end,
            "val":   (dates > train_end) & (dates <= val_end),
            "test":  dates > val_end,
        }

        close_prices = raw_data[ticker]["Adj Close"].reindex(dates).values

        ticker_splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for split_name, mask in masks.items():
            X = feat_df.loc[mask].values.astype(np.float32)
            y = lab_ser.loc[mask].values.astype(np.int64)
            d = dates[mask]
            c = close_prices[mask.values]
            ticker_splits[split_name] = (X, y, d, c)
            logger.debug(f"[{ticker}] {split_name}: {len(X)} samples")

        splits[ticker] = ticker_splits
        all_train_X.append(ticker_splits["train"][0])

    # ── Fit scaler on combined training features only ──────────────────────
    all_train = np.vstack(all_train_X)
    scaler = StandardScaler()
    scaler.fit(all_train)
    logger.info(f"Scaler fitted on {len(all_train)} training samples "
                f"({len(processed)} tickers)")

    # ── Apply scaler to every split ────────────────────────────────────────
    for ticker in splits:
        new_ticker_splits = {}
        for split_name, (X, y, d, c) in splits[ticker].items():
            X_scaled = scaler.transform(X).astype(np.float32)
            new_ticker_splits[split_name] = (X_scaled, y, d, c)
        splits[ticker] = new_ticker_splits

    return splits, scaler
