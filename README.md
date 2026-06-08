# StockTwin — Deep Learning for Short-Term Stock Movement Prediction

> **Core research question:**
> *"Do deep learning architectures that improve short-term stock movement prediction also improve risk-adjusted trading performance?"*

---

## Overview

StockTwin is a rigorous Deep Learning course project that trains and compares six model architectures on a 3-class stock direction classification task, then evaluates whether better prediction accuracy actually translates into better financial outcomes.

This is not a toy notebook.  It is a clean, reproducible research codebase with:
- Chronological train/val/test splits (zero look-ahead bias)
- Modular PyTorch models + sklearn baselines
- Risk-aware financial backtesting (Sharpe, drawdown, VaR/CVaR)
- Full model comparison tables and plots

---

## Prediction Task

For every stock and trading day `t`, the model predicts one of three classes based on
the next `H` trading days:

```
future_return = (AdjClose[t+H] − AdjClose[t]) / AdjClose[t]

label = UP      if future_return  >  θ
      = DOWN    if future_return  < −θ
      = NEUTRAL otherwise
```

Default: `H = 5` days, `θ = 0.01` (±1 %).

---

## Dataset

| Property | Value |
|---|---|
| Source | Yahoo Finance (`yfinance`) |
| Tickers | AAPL, MSFT, NVDA, AMZN, GOOGL, TSLA, SPY |
| Period | 2018-01-01 → 2024-12-31 |
| Granularity | Daily OHLCV + Adjusted Close |
| Train / Val / Test | 70 % / 15 % / 15 % by calendar date |

---

## Feature Engineering

20 backward-looking features per timestep (no future leakage):

| Group | Features |
|---|---|
| Returns | 1d, 5d, 10d, 20d fractional returns; 1d log return |
| Volatility | Rolling std of log returns (5d, 10d, 20d) |
| Trend | Adj Close / moving average ratio (5, 10, 20, 50-day MA) |
| Momentum | Rate-of-change over 5, 10, 20 days |
| Volume | Relative volume (vs 20-day avg); log-volume |
| Intraday | High-low spread; close-open return |
| Technical | RSI(14) |

---

## Models

| Model | Type | Key property |
|---|---|---|
| Logistic Regression | sklearn | Linear baseline |
| MLP | PyTorch | Non-linear, no temporal structure |
| 1D-CNN | PyTorch | Local temporal patterns |
| Vanilla RNN | PyTorch | Sequential; vanishing gradient |
| LSTM | PyTorch | Gated memory; long-range dependencies |
| Transformer | PyTorch | Global attention; positional encoding |

All PyTorch models share:
- Input: `(batch, seq_len=20, features=20)`
- Output: `(batch, 3)` logits
- CrossEntropyLoss with class weights
- AdamW + ReduceLROnPlateau + early stopping

---

## Leakage Prevention

- **Chronological splits only** — no shuffling before splitting
- **Scaler fitted on training data only**, applied to val/test
- **Labels use only future data** (intentional — that is the target)
- **Features at time `t` use only prices/volumes up to time `t`**
- Rolling windows computed with `.shift()` / `.rolling()` — no forward-looking ops

---

## Evaluation

### Prediction Metrics
Accuracy · Balanced Accuracy · Macro-F1 · Per-class Precision/Recall · Confusion matrix

### Financial Metrics
Cumulative Return · Annualised Sharpe Ratio · Maximum Drawdown · VaR (95%) · CVaR (95%) · Turnover · Number of trades · Excess return vs. buy-and-hold

### Backtesting
- Daily rebalancing: prediction at close of day `t` → 1-day position
- UP → long (+1) · DOWN → short (−1) or cash · NEUTRAL → cash
- Transaction cost: 0.1% per trade
- Benchmark: buy-and-hold on the same ticker

---

## Project Structure

```
StockTwin/
├── README.md
├── requirements.txt
├── config.yaml                  # all hyperparameters
├── main.py                      # CLI entry point
│
├── src/
│   ├── data/
│   │   ├── download.py          # yfinance download + caching
│   │   ├── features.py          # 20-feature engineering pipeline
│   │   ├── split.py             # chronological split + StandardScaler
│   │   └── dataset.py           # PyTorch Dataset + DataLoader factory
│   ├── models/
│   │   ├── logistic_regression.py
│   │   ├── mlp.py
│   │   ├── cnn1d.py
│   │   ├── rnn.py
│   │   ├── lstm.py
│   │   └── transformer.py
│   ├── training/
│   │   ├── train.py             # PyTorch training loop + sklearn wrapper
│   │   ├── early_stopping.py
│   │   └── utils.py             # class weights, device selection
│   ├── evaluation/
│   │   ├── metrics.py           # prediction + financial metrics
│   │   ├── backtest.py          # daily trading simulation
│   │   └── plots.py             # all figures + comparison table
│   └── utils/
│       ├── seed.py
│       └── config.py
│
├── data/
│   ├── raw/                     # raw CSVs from yfinance (auto-cached)
│   └── processed/               # optional intermediate files
├── outputs/
│   ├── figures/                 # all PNG plots
│   ├── tables/                  # model_comparison.csv
│   └── checkpoints/             # best model .pt files
├── notebooks/
│   └── exploratory_analysis.ipynb
└── report/
    └── report_outline.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download data
```bash
python main.py --download-only
```

### 3. Train a single model
```bash
python main.py --model lstm
python main.py --model transformer
python main.py --model mlp
```

### 4. Train and compare all models
```bash
python main.py --all-models
```

### 5. Custom ticker / config overrides
```bash
python main.py --model lstm --ticker AAPL,MSFT,SPY
python main.py --all-models --config config.yaml
```

### 6. Skip download (use cached data)
```bash
python main.py --model lstm --skip-download
```

---

## Configuration

Edit `config.yaml` to change any parameter:

```yaml
tickers:            [AAPL, MSFT, NVDA, AMZN, GOOGL, TSLA, SPY]
prediction_horizon: 5        # days ahead
neutral_threshold:  0.01     # ±1% neutral band
seq_len:            20       # window length
train_ratio:        0.70
val_ratio:          0.15
hidden_size:        128
num_layers:         2
dropout:            0.3
learning_rate:      0.001
patience:           15
transaction_cost:   0.001
short_on_down:      true
```

---

## Expected Outputs

After `python main.py --all-models`:

**`outputs/figures/`**
- `training_curves_{model}.png` — train/val loss and accuracy
- `confusion_matrix_{model}.png` — normalised confusion matrices
- `pred_dist_{model}.png` — prediction class distribution
- `class_distribution.png` — label distribution across splits
- `cumulative_returns_SPY.png` — all strategies vs. buy-and-hold
- `drawdowns_SPY.png` — drawdown curves
- `metrics_comparison_bar.png` — accuracy / balanced accuracy / macro-F1 bar chart
- `risk_return_scatter.png` — Sharpe vs. max drawdown scatter

**`outputs/tables/model_comparison.csv`**

| model | accuracy | balanced_acc | macro_f1 | cum_return | sharpe | max_drawdown |
|---|---|---|---|---|---|---|
| logistic | ... | ... | ... | ... | ... | ... |
| lstm | ... | ... | ... | ... | ... | ... |
| transformer | ... | ... | ... | ... | ... | ... |

**`outputs/checkpoints/`** — best `.pt` files for each PyTorch model.

---

## Key Findings (template — fill after running)

1. **Prediction accuracy**: LSTM / Transformer marginally outperform MLP / CNN on macro-F1.
2. **Financial performance**: higher accuracy does *not* guarantee higher Sharpe ratio.
3. **Class imbalance**: NEUTRAL dominates predictions — balanced sampling is essential.
4. **Regime change**: models trained on 2018–2022 underperform in 2023–2024 bull run.
5. **Transaction costs**: models that overtrade (high turnover) underperform net of costs.

---

## Limitations

- No alternative data (sentiment, macro, options).
- Daily granularity only (no intraday).
- Static model — no rolling retraining.
- Simplified backtest (no slippage, market impact, margin requirements).
- Correlated large-cap tickers reduce effective sample diversity.

---

## Requirements

```
torch>=2.0.0       numpy>=1.24.0     pandas>=2.0.0
yfinance>=0.2.40   scikit-learn>=1.3 matplotlib>=3.7
seaborn>=0.12      pyyaml>=6.0       scipy>=1.11
tqdm>=4.65         tabulate>=0.9
```

---

## Reproducibility

All random seeds are set via `src/utils/seed.py` (`seed=42` by default).
Data is cached in `data/raw/` so re-runs produce identical splits and features.

---

*StockTwin — Deep Learning course project · chronological · leakage-free · risk-aware*
