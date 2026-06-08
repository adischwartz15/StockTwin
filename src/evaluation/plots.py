from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for all environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from tabulate import tabulate

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGURES_DIR = Path("outputs/figures")
TABLES_DIR  = Path("outputs/tables")


def _savefig(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved figure → {path}")


# ─── training curves ──────────────────────────────────────────────────────────

def plot_training_curves(history: Dict, model_name: str) -> None:
    """Plot train/val loss and accuracy over epochs."""
    if len(history.get("train_loss", [])) <= 1:
        return   # sklearn models have no meaningful curve

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss")
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].set_xlabel("Epoch");  axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc")
    axes[1].set_title(f"{model_name} — Accuracy")
    axes[1].set_xlabel("Epoch");  axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.suptitle(f"Training History — {model_name}", fontsize=13)
    _savefig(fig, f"training_curves_{model_name}.png")


# ─── confusion matrix ─────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    class_names: List[str] = ["DOWN", "NEUTRAL", "UP"],
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (normalised) — {model_name}")
    _savefig(fig, f"confusion_matrix_{model_name}.png")


# ─── prediction distribution ─────────────────────────────────────────────────

def plot_prediction_distribution(
    predictions: np.ndarray,
    model_name:  str,
    class_names: List[str] = ["DOWN", "NEUTRAL", "UP"],
) -> None:
    counts = np.bincount(predictions, minlength=3)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(class_names, counts, color=["tomato", "steelblue", "seagreen"])
    ax.set_title(f"Prediction Distribution — {model_name}")
    ax.set_ylabel("Count")
    for i, c in enumerate(counts):
        ax.text(i, c + max(counts) * 0.01, str(c), ha="center")
    _savefig(fig, f"pred_dist_{model_name}.png")


# ─── class distribution ───────────────────────────────────────────────────────

def plot_class_distribution(
    train_labels: np.ndarray,
    val_labels:   np.ndarray,
    test_labels:  np.ndarray,
    class_names:  List[str] = ["DOWN", "NEUTRAL", "UP"],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, labels, split in zip(axes,
                                  [train_labels, val_labels, test_labels],
                                  ["Train", "Val", "Test"]):
        counts = np.bincount(labels, minlength=3)
        ax.bar(class_names, counts, color=["tomato", "steelblue", "seagreen"])
        ax.set_title(split)
        ax.set_ylabel("Count")
    fig.suptitle("Class Distribution per Split", fontsize=13)
    _savefig(fig, "class_distribution.png")


# ─── backtest plots ───────────────────────────────────────────────────────────

def plot_cumulative_returns(
    backtest_results: Dict[str, Dict],
    ticker: str = "SPY",
) -> None:
    """Cumulative return curves for all models on one ticker."""
    if ticker not in next(iter(backtest_results.values()), {}):
        # try first available ticker
        first_result = next(iter(backtest_results.values()))
        if not first_result:
            return
        ticker = list(first_result.keys())[0]

    fig, ax = plt.subplots(figsize=(12, 6))
    plotted_bah = False

    for model_name, ticker_results in backtest_results.items():
        if ticker not in ticker_results:
            continue
        res = ticker_results[ticker]
        ax.plot(res["portfolio"], label=model_name)
        if not plotted_bah:
            ax.plot(res["bah_portfolio"], "k--", linewidth=2, label="Buy & Hold")
            plotted_bah = True

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(f"Cumulative Returns — {ticker}")
    ax.set_xlabel("Trading Days"); ax.set_ylabel("Portfolio Value (start=1.0)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend(ncol=2)
    _savefig(fig, f"cumulative_returns_{ticker}.png")


def plot_drawdowns(
    backtest_results: Dict[str, Dict],
    ticker: str = "SPY",
) -> None:
    """Maximum drawdown curves for all models."""
    if ticker not in next(iter(backtest_results.values()), {}):
        first_result = next(iter(backtest_results.values()))
        if not first_result:
            return
        ticker = list(first_result.keys())[0]

    fig, ax = plt.subplots(figsize=(12, 5))

    for model_name, ticker_results in backtest_results.items():
        if ticker not in ticker_results:
            continue
        portfolio = ticker_results[ticker]["portfolio"]
        running_max = np.maximum.accumulate(portfolio)
        drawdown    = (portfolio - running_max) / (running_max + 1e-10)
        ax.plot(drawdown, label=model_name)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(f"Drawdown Curves — {ticker}")
    ax.set_xlabel("Trading Days"); ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.legend(ncol=2)
    _savefig(fig, f"drawdowns_{ticker}.png")


def plot_risk_return_scatter(
    metrics_table: pd.DataFrame,
) -> None:
    """Sharpe ratio vs cumulative return scatter plot."""
    if "annualised_sharpe" not in metrics_table.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in metrics_table.iterrows():
        ax.scatter(
            row.get("max_drawdown", 0),
            row.get("annualised_sharpe", 0),
            s=120, zorder=5,
        )
        ax.annotate(
            row.name,
            (row.get("max_drawdown", 0), row.get("annualised_sharpe", 0)),
            textcoords="offset points", xytext=(6, 4), fontsize=9,
        )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Max Drawdown"); ax.set_ylabel("Annualised Sharpe")
    ax.set_title("Risk-Return Comparison")
    _savefig(fig, "risk_return_scatter.png")


# ─── comparison tables ────────────────────────────────────────────────────────

def save_metrics_table(
    prediction_metrics: Dict[str, Dict],
    financial_metrics:  Dict[str, Dict],
    ticker_for_finance: str = "SPY",
) -> pd.DataFrame:
    """Build, display, and save the full model comparison table."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, pm in prediction_metrics.items():
        row = {
            "model":        model_name,
            "accuracy":     pm.get("accuracy",     "-"),
            "balanced_acc": pm.get("balanced_acc",  "-"),
            "macro_f1":     pm.get("macro_f1",      "-"),
        }
        # Financial metrics for the reference ticker
        fin = financial_metrics.get(model_name, {}).get(ticker_for_finance, {})
        row["cum_return"]  = fin.get("cumulative_return",   "-")
        row["sharpe"]      = fin.get("annualised_sharpe",   "-")
        row["max_drawdown"]= fin.get("max_drawdown",        "-")
        row["excess_ret"]  = fin.get("excess_return",       "-")
        rows.append(row)

    df = pd.DataFrame(rows).set_index("model")
    csv_path = TABLES_DIR / "model_comparison.csv"
    df.to_csv(csv_path)
    logger.info(f"Saved comparison table → {csv_path}")

    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)
    print(tabulate(df, headers="keys", tablefmt="github", floatfmt=".4f"))
    print("=" * 80 + "\n")

    return df


def plot_metrics_comparison(df: pd.DataFrame) -> None:
    """Bar chart comparing prediction metrics across models."""
    metric_cols = [c for c in ["accuracy", "balanced_acc", "macro_f1"] if c in df.columns]
    if not metric_cols:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    df[metric_cols].plot(kind="bar", ax=ax, rot=30)
    ax.set_title("Prediction Metrics Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    _savefig(fig, "metrics_comparison_bar.png")
