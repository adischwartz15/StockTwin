from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.metrics import compute_financial_metrics

logger = logging.getLogger(__name__)

LABEL_DOWN    = 0
LABEL_NEUTRAL = 1
LABEL_UP      = 2


def run_backtest(
    predictions:       np.ndarray,     # shape (N,)  values in {0, 1, 2}
    close_prices:      np.ndarray,     # shape (N+1,) or (N,) — see note below
    transaction_cost:  float = 0.001,
    short_on_down:     bool  = True,
) -> Dict:
    """
    Simulate a daily-rebalancing strategy based on model predictions.

    Timing convention:
        predictions[i]  is made at close of trading day i  (end of window)
        positions[i]    is the position held from day i → i+1
        return[i]       = (close[i+1] - close[i]) / close[i]

    So we need close_prices of length at least len(predictions) + 1.
    If len(close_prices) == len(predictions), we drop the last prediction.

    Position mapping:
        UP      → +1.0  (long)
        DOWN    → −1.0  (short, if short_on_down) or 0.0  (cash)
        NEUTRAL →  0.0  (cash)

    Transaction cost is subtracted once per position *change*, proportional
    to the magnitude of the change (e.g. long→short = cost × 2).

    Returns a rich dict consumed by evaluate_model() and plots.py.
    """
    n = len(predictions)

    # Ensure we have enough price data
    if len(close_prices) <= n:
        close_prices = close_prices            # last return will be dropped
        n = len(close_prices) - 1
        predictions = predictions[:n]

    # Compute daily returns for the price series
    daily_returns = np.diff(close_prices[:n + 1]) / (close_prices[:n] + 1e-10)

    # ── Build position series ──────────────────────────────────────────────
    positions = np.zeros(n, dtype=float)
    for i, pred in enumerate(predictions):
        if pred == LABEL_UP:
            positions[i] = 1.0
        elif pred == LABEL_DOWN:
            positions[i] = -1.0 if short_on_down else 0.0
        # NEUTRAL → 0 (already set)

    # ── Strategy returns with transaction costs ───────────────────────────
    strategy_returns = positions * daily_returns    # (n,)

    prev_positions = np.concatenate([[0.0], positions[:-1]])
    position_changes = np.abs(positions - prev_positions)
    transaction_costs_arr = transaction_cost * position_changes

    strategy_returns -= transaction_costs_arr

    # ── Portfolio value (starts at 1.0) ───────────────────────────────────
    portfolio = np.concatenate([[1.0], np.cumprod(1.0 + strategy_returns)])

    # ── Buy-and-hold baseline ─────────────────────────────────────────────
    bah_returns   = daily_returns
    bah_portfolio = np.concatenate([[1.0], np.cumprod(1.0 + bah_returns)])

    # ── Financial metrics ─────────────────────────────────────────────────
    fin_metrics = compute_financial_metrics(
        portfolio=portfolio,
        strategy_returns=strategy_returns,
        bah_portfolio=bah_portfolio,
        positions=positions,
    )

    return {
        "portfolio":          portfolio,          # (n+1,)
        "bah_portfolio":      bah_portfolio,      # (n+1,)
        "strategy_returns":   strategy_returns,   # (n,)
        "bah_returns":        bah_returns,        # (n,)
        "positions":          positions,          # (n,)
        "close_prices":       close_prices[:n + 1],
        **fin_metrics,
    }


def backtest_from_dataset(
    predictions:   np.ndarray,
    test_dataset,              # StockWindowDataset
    tickers:       List[str],
    transaction_cost: float = 0.001,
    short_on_down:    bool  = True,
) -> Dict[str, Dict]:
    """
    Run per-ticker backtests using test dataset metadata.

    Returns {ticker: backtest_result_dict}.
    """
    import pandas as pd

    results: Dict[str, Dict] = {}

    for ticker in tickers:
        mask = np.array([t == ticker for t in test_dataset.tickers])
        if mask.sum() == 0:
            logger.warning(f"No test samples for {ticker}")
            continue

        ticker_preds  = predictions[mask]
        ticker_closes = np.array(test_dataset.close_prices)[mask]

        # Extend close_prices by one so we can compute the last return.
        # The last close in the window is used as-is; for the +1 price we
        # duplicate the last value (making the last return 0).  This
        # slightly underestimates performance but avoids index errors.
        extended_closes = np.append(ticker_closes, ticker_closes[-1])

        result = run_backtest(
            predictions=ticker_preds,
            close_prices=extended_closes,
            transaction_cost=transaction_cost,
            short_on_down=short_on_down,
        )
        results[ticker] = result
        logger.info(
            f"[{ticker}] Backtest — cum_ret={result['cumulative_return']:.2%}  "
            f"sharpe={result['annualised_sharpe']:.2f}  "
            f"max_dd={result['max_drawdown']:.2%}"
        )

    return results
