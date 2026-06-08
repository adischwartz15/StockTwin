from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical list of feature columns produced by build_features()
FEATURE_COLS: List[str] = [
    "return_1d", "return_5d", "return_10d", "return_20d",
    "log_return_1d",
    "volatility_5d", "volatility_10d", "volatility_20d",
    "ma_ratio_5", "ma_ratio_10", "ma_ratio_20", "ma_ratio_50",
    "momentum_5d", "momentum_10d", "momentum_20d",
    "relative_volume",
    "log_volume",
    "high_low_spread",
    "close_open_return",
    "rsi_14",
]

# Class labels
LABEL_DOWN = 0
LABEL_NEUTRAL = 1
LABEL_UP = 2
LABEL_NAMES = {LABEL_DOWN: "DOWN", LABEL_NEUTRAL: "NEUTRAL", LABEL_UP: "UP"}


# ─── individual indicator helpers ─────────────────────────────────────────────

def _rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100.0 - 100.0 / (1.0 + rs)


# ─── main pipeline ────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute backward-looking technical features from OHLCV + Adj Close.

    All features use only current and past data — no future leakage.
    Returns a DataFrame whose columns are exactly FEATURE_COLS.
    Rows with NaN (startup of rolling windows) are retained here and
    dropped later by drop_na_rows().
    """
    out = pd.DataFrame(index=df.index)
    price = df["Adj Close"]
    volume = df["Volume"].astype(float)

    # Returns
    out["return_1d"]  = price.pct_change(1)
    out["return_5d"]  = price.pct_change(5)
    out["return_10d"] = price.pct_change(10)
    out["return_20d"] = price.pct_change(20)

    # Log returns
    log_ret = np.log(price / price.shift(1))
    out["log_return_1d"] = log_ret

    # Realised volatility (std of daily log returns)
    out["volatility_5d"]  = log_ret.rolling(5).std()
    out["volatility_10d"] = log_ret.rolling(10).std()
    out["volatility_20d"] = log_ret.rolling(20).std()

    # Moving-average ratios  (price / MA — deviation from trend)
    for w in [5, 10, 20, 50]:
        ma = price.rolling(w).mean()
        out[f"ma_ratio_{w}"] = price / ma

    # Momentum / rate-of-change
    out["momentum_5d"]  = price / price.shift(5)  - 1.0
    out["momentum_10d"] = price / price.shift(10) - 1.0
    out["momentum_20d"] = price / price.shift(20) - 1.0

    # Volume features
    vol_ma20 = volume.rolling(20).mean()
    out["relative_volume"] = volume / (vol_ma20 + 1e-10)
    out["log_volume"]      = np.log(volume + 1.0)

    # Intraday price features (use raw OHLC, not adj)
    out["high_low_spread"]    = (df["High"] - df["Low"]) / df["Adj Close"]
    out["close_open_return"]  = (df["Close"] - df["Open"]) / (df["Open"] + 1e-10)

    # RSI
    out["rsi_14"] = _rsi(price, 14) / 100.0   # scale to [0, 1]

    assert list(out.columns) == FEATURE_COLS, \
        f"Column mismatch: {list(out.columns)} vs {FEATURE_COLS}"
    return out


def build_labels(
    df: pd.DataFrame,
    horizon: int = 5,
    threshold: float = 0.01,
) -> pd.Series:
    """
    Compute 3-class label for each row based on FUTURE price movement.

    label[t] = UP   if (price[t+horizon] - price[t]) / price[t] > threshold
             = DOWN if (price[t+horizon] - price[t]) / price[t] < -threshold
             = NEUTRAL otherwise

    The last `horizon` rows get NaN labels (no future data available).
    """
    price = df["Adj Close"]
    future_ret = (price.shift(-horizon) - price) / price

    labels = pd.Series(
        np.where(
            future_ret >  threshold, LABEL_UP,
            np.where(future_ret < -threshold, LABEL_DOWN, LABEL_NEUTRAL),
        ),
        index=df.index,
        dtype=float,
    )
    # Mark the last `horizon` rows NaN (no future price available)
    labels.iloc[-horizon:] = np.nan
    return labels


def process_ticker(
    df: pd.DataFrame,
    horizon: int = 5,
    threshold: float = 0.01,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Full feature + label pipeline for one ticker.

    Returns
    -------
    features : pd.DataFrame  (rows with any NaN removed)
    labels   : pd.Series     (aligned with features, no NaN)
    """
    features = build_features(df)
    labels   = build_labels(df, horizon, threshold)

    combined = features.copy()
    combined["_label"] = labels

    # Drop rows where either features or label are NaN
    combined.dropna(inplace=True)
    combined.replace([np.inf, -np.inf], np.nan, inplace=True)
    combined.dropna(inplace=True)

    feat_clean   = combined[FEATURE_COLS]
    label_clean  = combined["_label"].astype(int)

    logger.debug(f"After cleaning: {len(feat_clean)} rows, "
                 f"label dist {label_clean.value_counts().to_dict()}")
    return feat_clean, label_clean


def process_all_tickers(
    raw_data: Dict[str, pd.DataFrame],
    horizon: int = 5,
    threshold: float = 0.01,
) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Process every ticker, return {ticker: (features, labels)}."""
    processed: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    for ticker, df in raw_data.items():
        try:
            feat, lab = process_ticker(df, horizon, threshold)
            if len(feat) < 100:
                logger.warning(f"[{ticker}] Only {len(feat)} clean rows — skipping")
                continue
            processed[ticker] = (feat, lab)
            logger.info(f"[{ticker}] {len(feat)} rows, "
                        f"UP={int((lab==LABEL_UP).sum())} "
                        f"NEUT={int((lab==LABEL_NEUTRAL).sum())} "
                        f"DOWN={int((lab==LABEL_DOWN).sum())}")
        except Exception as exc:
            logger.error(f"[{ticker}] Feature engineering failed: {exc}", exc_info=True)
    return processed
