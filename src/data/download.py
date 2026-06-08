from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def download_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    save_dir: str = "data/raw",
    force_download: bool = False,
) -> Optional[pd.DataFrame]:
    """Download OHLCV + Adj Close for a single ticker and cache to CSV."""
    save_path = Path(save_dir) / f"{ticker}.csv"

    if save_path.exists() and not force_download:
        logger.info(f"[{ticker}] Loading from cache: {save_path}")
        df = pd.read_csv(save_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=False)
        df.index = df.index.tz_localize(None)
        return df

    logger.info(f"[{ticker}] Downloading {start_date} → {end_date}")
    try:
        raw = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False,
        )
    except Exception as exc:
        logger.error(f"[{ticker}] Download failed: {exc}")
        return None

    if raw.empty:
        logger.warning(f"[{ticker}] No data returned")
        return None

    # yfinance ≥0.2.x may return MultiIndex columns when downloading a single
    # ticker; flatten them if needed.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
    missing = required - set(raw.columns)
    if missing:
        logger.error(f"[{ticker}] Missing columns after download: {missing}")
        return None

    df = raw[list(required)].copy()
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize(None)
    df.index.name = "Date"

    # Drop rows where all price columns are NaN (non-trading days slipped in)
    df.dropna(subset=["Close", "Adj Close"], inplace=True)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path)
    logger.info(f"[{ticker}] Saved {len(df)} rows → {save_path}")
    return df


def download_all(
    tickers: List[str],
    start_date: str,
    end_date: str,
    save_dir: str = "data/raw",
    force_download: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Download data for all tickers.  Returns only successfully downloaded ones."""
    data: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = download_ticker(t, start_date, end_date, save_dir, force_download)
        if df is not None and len(df) > 50:
            data[t] = df
        else:
            logger.warning(f"[{t}] Skipped (too few rows or failed)")

    logger.info(f"Downloaded {len(data)}/{len(tickers)} tickers successfully")
    return data
