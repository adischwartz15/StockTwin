from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

CLASS_NAMES = ["DOWN", "NEUTRAL", "UP"]
NUM_CLASSES = 3


# ─── prediction quality metrics ───────────────────────────────────────────────

def compute_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict:
    """
    Compute all prediction-quality metrics for a 3-class problem.

    Returns a flat dictionary suitable for tabular display.
    """
    acc     = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    result = {
        "accuracy":         round(acc,      4),
        "balanced_acc":     round(bal_acc,  4),
        "macro_f1":         round(macro_f1, 4),
        "confusion_matrix": cm,
    }
    for i, name in enumerate(CLASS_NAMES):
        result[f"precision_{name}"] = round(float(precision[i]), 4)
        result[f"recall_{name}"]    = round(float(recall[i]),    4)
        result[f"f1_{name}"]        = round(float(f1[i]),        4)
        result[f"support_{name}"]   = int(support[i])

    return result


# ─── financial / risk metrics ─────────────────────────────────────────────────

def _annualised_sharpe(returns: np.ndarray, trading_days: int = 252) -> float:
    """Annualised Sharpe ratio (risk-free rate = 0)."""
    if len(returns) == 0 or np.std(returns) < 1e-12:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(trading_days))


def _max_drawdown(portfolio: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of a portfolio value series."""
    running_max = np.maximum.accumulate(portfolio)
    drawdowns   = (portfolio - running_max) / (running_max + 1e-10)
    return float(np.min(drawdowns))


def _var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical Value-at-Risk (negative number = loss at that percentile)."""
    return float(np.percentile(returns, (1 - confidence) * 100))


def _cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical Conditional VaR (Expected Shortfall)."""
    var = _var(returns, confidence)
    tail = returns[returns <= var]
    return float(np.mean(tail)) if len(tail) > 0 else var


def compute_financial_metrics(
    portfolio: np.ndarray,
    strategy_returns: np.ndarray,
    bah_portfolio: np.ndarray,
    positions: np.ndarray,
    trading_days: int = 252,
) -> Dict:
    """
    Compute financial metrics for a backtested strategy.

    Parameters
    ----------
    portfolio          : portfolio value time series starting at 1.0
    strategy_returns   : daily strategy returns (not including initial 1.0)
    bah_portfolio      : buy-and-hold portfolio for the same period
    positions          : position array (−1, 0, 1) aligned with returns
    """
    cum_ret    = float(portfolio[-1] - 1.0)
    sharpe     = _annualised_sharpe(strategy_returns, trading_days)
    max_dd     = _max_drawdown(portfolio)
    var_95     = _var(strategy_returns, 0.95)
    cvar_95    = _cvar(strategy_returns, 0.95)
    bah_ret    = float(bah_portfolio[-1] - 1.0)
    turnover   = float(np.mean(np.abs(np.diff(positions))) if len(positions) > 1 else 0.0)
    n_trades   = int(np.sum(np.abs(np.diff(positions)) > 0))

    return {
        "cumulative_return":      round(cum_ret,  4),
        "annualised_sharpe":      round(sharpe,   4),
        "max_drawdown":           round(max_dd,   4),
        "var_95":                 round(var_95,   6),
        "cvar_95":                round(cvar_95,  6),
        "bah_cumulative_return":  round(bah_ret,  4),
        "excess_return":          round(cum_ret - bah_ret, 4),
        "avg_daily_turnover":     round(turnover, 4),
        "num_trades":             n_trades,
    }
