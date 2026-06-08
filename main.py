#!/usr/bin/env python
"""
StockTwin — main experiment runner
====================================
Usage examples:
    python main.py --model lstm
    python main.py --model transformer --config config.yaml
    python main.py --all-models
    python main.py --download-only
    python main.py --model mlp --skip-download
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ── make project root importable ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config import load_config, Config
from src.utils.seed   import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

SKLEARN_MODELS = {"logistic"}
PYTORCH_MODELS = {"mlp", "cnn", "rnn", "lstm", "transformer"}
ALL_MODELS     = list(SKLEARN_MODELS) + list(PYTORCH_MODELS)


# ─── model factory ────────────────────────────────────────────────────────────

def build_model(model_name: str, cfg: Config, num_features: int, num_classes: int = 3):
    """Instantiate a model by name."""
    if model_name == "logistic":
        from src.models.logistic_regression import LogisticRegressionClassifier
        return LogisticRegressionClassifier(random_state=cfg.seed)

    if model_name == "mlp":
        from src.models.mlp import MLP
        return MLP(cfg.seq_len, num_features, cfg.hidden_size, cfg.num_layers,
                   num_classes, cfg.dropout)

    if model_name == "cnn":
        from src.models.cnn1d import CNN1D
        return CNN1D(cfg.seq_len, num_features, cfg.hidden_size, num_classes, cfg.dropout)

    if model_name == "rnn":
        from src.models.rnn import VanillaRNN
        return VanillaRNN(num_features, cfg.hidden_size, cfg.num_layers,
                          num_classes, cfg.dropout)

    if model_name == "lstm":
        from src.models.lstm import LSTMModel
        return LSTMModel(num_features, cfg.hidden_size, cfg.num_layers,
                         num_classes, cfg.dropout)

    if model_name == "transformer":
        from src.models.transformer import TransformerEncoder
        return TransformerEncoder(
            num_features, d_model=cfg.hidden_size,
            num_heads=cfg.num_heads, num_layers=cfg.num_layers,
            dim_feedforward=cfg.dim_feedforward,
            num_classes=num_classes, dropout=cfg.dropout,
        )

    raise ValueError(f"Unknown model: {model_name}")


# ─── single-model experiment ──────────────────────────────────────────────────

def run_experiment(
    model_name: str,
    cfg: Config,
    train_dataset,
    val_dataset,
    test_dataset,
    tickers: List[str],
    no_plots: bool = False,
) -> Dict:
    """Train, evaluate, and backtest one model.  Returns results dict."""
    from src.data.dataset import make_loader
    from src.training.train import (
        train_pytorch, train_sklearn,
        predict_pytorch, predict_sklearn,
    )
    from src.evaluation.metrics import compute_prediction_metrics
    from src.evaluation.backtest import backtest_from_dataset
    from src.evaluation.plots import (
        plot_training_curves, plot_confusion_matrix,
        plot_prediction_distribution,
    )

    logger.info(f"\n{'='*60}\n  Running: {model_name.upper()}\n{'='*60}")
    num_features = train_dataset.num_features
    model = build_model(model_name, cfg, num_features)
    checkpoint = f"outputs/checkpoints/{model_name}_best.pt"

    # ── train ──────────────────────────────────────────────────────────────
    if model_name in SKLEARN_MODELS:
        model, history = train_sklearn(model, train_dataset, val_dataset)
    else:
        train_loader = make_loader(train_dataset, cfg.batch_size,
                                   shuffle=False, balanced=True)
        val_loader   = make_loader(val_dataset,   cfg.batch_size)
        model, history = train_pytorch(
            model, train_loader, val_loader,
            train_labels=train_dataset.labels,
            num_epochs=cfg.num_epochs,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            grad_clip=cfg.grad_clip,
            patience=cfg.patience,
            checkpoint_path=checkpoint,
            device_str=cfg.device,
        )

    # ── predict on test ────────────────────────────────────────────────────
    if model_name in SKLEARN_MODELS:
        test_preds, test_probs = predict_sklearn(model, test_dataset)
    else:
        test_loader  = make_loader(test_dataset, cfg.batch_size)
        test_preds, test_probs = predict_pytorch(model, test_loader, cfg.device)

    y_true = test_dataset.labels

    # ── prediction metrics ─────────────────────────────────────────────────
    pred_metrics = compute_prediction_metrics(y_true, test_preds)
    logger.info(
        f"  Accuracy={pred_metrics['accuracy']:.3f}  "
        f"Balanced={pred_metrics['balanced_acc']:.3f}  "
        f"MacroF1={pred_metrics['macro_f1']:.3f}"
    )

    # ── backtest ───────────────────────────────────────────────────────────
    fin_results = backtest_from_dataset(
        test_preds, test_dataset, tickers,
        transaction_cost=cfg.transaction_cost,
        short_on_down=cfg.short_on_down,
    )

    # ── plots ──────────────────────────────────────────────────────────────
    if not no_plots:
        plot_training_curves(history, model_name)
        plot_confusion_matrix(pred_metrics["confusion_matrix"], model_name)
        plot_prediction_distribution(test_preds, model_name)

    return {
        "model":             model,
        "history":           history,
        "test_predictions":  test_preds,
        "test_probs":        test_probs,
        "pred_metrics":      pred_metrics,
        "fin_results":       fin_results,
    }


# ─── pipeline ─────────────────────────────────────────────────────────────────

def build_pipeline(cfg: Config, force_download: bool = False):
    """Download → features → split → datasets.  Returns train/val/test datasets."""
    from src.data.download  import download_all
    from src.data.features  import process_all_tickers
    from src.data.split     import split_and_scale
    from src.data.dataset   import build_datasets

    raw_data = download_all(
        cfg.tickers, cfg.start_date, cfg.end_date,
        save_dir="data/raw", force_download=force_download,
    )
    if not raw_data:
        raise RuntimeError("No data downloaded — check tickers / dates / network")

    processed = process_all_tickers(raw_data, cfg.prediction_horizon, cfg.neutral_threshold)
    if not processed:
        raise RuntimeError("Feature engineering returned empty results")

    splits, scaler = split_and_scale(
        processed, raw_data,
        train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio,
    )

    train_ds, val_ds, test_ds = build_datasets(splits, seq_len=cfg.seq_len)
    logger.info(
        f"Dataset sizes — "
        f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}  "
        f"features={train_ds.num_features}"
    )

    # Class distribution summary
    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        counts = np.bincount(ds.labels, minlength=3)
        logger.info(f"  {name}: DOWN={counts[0]}  NEUTRAL={counts[1]}  UP={counts[2]}")

    return train_ds, val_ds, test_ds, list(processed.keys())


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="StockTwin — Deep Learning for stock movement prediction"
    )
    p.add_argument("--model", default="lstm",
                   choices=ALL_MODELS,
                   help="Model to train (default: lstm)")
    p.add_argument("--all-models", action="store_true",
                   help="Train and compare all models")
    p.add_argument("--config", default="config.yaml",
                   help="Path to config YAML (default: config.yaml)")
    p.add_argument("--download-only", action="store_true",
                   help="Only download data and exit")
    p.add_argument("--force-download", action="store_true",
                   help="Re-download even if cached")
    p.add_argument("--skip-download", action="store_true",
                   help="Use cached data only (no network calls)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip generating figures")
    p.add_argument("--ticker", default=None,
                   help="Override tickers (comma-separated, e.g. AAPL,MSFT)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Config ─────────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    if args.ticker:
        cfg.tickers = [t.strip().upper() for t in args.ticker.split(",")]
    set_seed(cfg.seed)
    logger.info(f"Config loaded — tickers={cfg.tickers}  device={cfg.device}")

    # ── Download-only mode ─────────────────────────────────────────────────
    if args.download_only:
        from src.data.download import download_all
        download_all(cfg.tickers, cfg.start_date, cfg.end_date,
                     force_download=args.force_download)
        return

    # ── Full data pipeline ─────────────────────────────────────────────────
    train_ds, val_ds, test_ds, active_tickers = build_pipeline(
        cfg, force_download=args.force_download
    )

    # Plot class distribution once
    if not args.no_plots:
        from src.evaluation.plots import plot_class_distribution
        plot_class_distribution(train_ds.labels, val_ds.labels, test_ds.labels)

    # ── Experiment(s) ──────────────────────────────────────────────────────
    models_to_run = ALL_MODELS if args.all_models else [args.model]
    all_pred_metrics: Dict[str, Dict] = {}
    all_fin_results:  Dict[str, Dict] = {}

    for model_name in models_to_run:
        try:
            result = run_experiment(
                model_name, cfg, train_ds, val_ds, test_ds,
                active_tickers, no_plots=args.no_plots,
            )
            all_pred_metrics[model_name] = result["pred_metrics"]
            all_fin_results[model_name]  = result["fin_results"]
        except Exception as exc:
            logger.error(f"[{model_name}] Experiment failed: {exc}", exc_info=True)

    if len(all_pred_metrics) > 0 and not args.no_plots:
        # ── Summary plots & tables ─────────────────────────────────────────
        from src.evaluation.plots import (
            save_metrics_table, plot_metrics_comparison,
            plot_cumulative_returns, plot_drawdowns, plot_risk_return_scatter,
        )

        ref_ticker = "SPY" if "SPY" in active_tickers else active_tickers[0]
        df_metrics = save_metrics_table(all_pred_metrics, all_fin_results, ref_ticker)
        plot_metrics_comparison(df_metrics)
        plot_cumulative_returns(all_fin_results, ticker=ref_ticker)
        plot_drawdowns(all_fin_results,          ticker=ref_ticker)
        plot_risk_return_scatter(df_metrics)

    logger.info("Done.  Outputs saved to outputs/")


if __name__ == "__main__":
    main()
