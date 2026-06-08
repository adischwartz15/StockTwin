# StockTwin — Report Outline

## Core Research Question

> **"Do deep learning architectures that improve short-term stock movement prediction also improve risk-adjusted trading performance?"**

This question challenges the naive assumption that a higher accuracy model is automatically a better *trading* model.
A model might predict directional moves correctly more often, yet still lose money due to overtrading, miscalibrated confidence on extreme moves, or poor performance during drawdown periods that matter most to a risk-aware investor.

---

## 1. Introduction and Motivation

- Stock price prediction is a canonical noisy time-series classification problem.
- Traditional approaches: technical analysis rules, ARIMA, linear classifiers.
- Deep learning promise: automatic feature extraction, non-linear pattern capture.
- Research gap: most papers report accuracy / F1 but not risk-adjusted returns.
- **This project asks**: does architectural complexity (RNN/LSTM/Transformer vs. MLP/LogReg) translate into better *financial* outcomes?

Key challenges:
- **Non-stationarity**: return distributions shift over time (regimes change).
- **Low signal-to-noise ratio**: daily stock returns are close to white noise.
- **Class imbalance**: neutral moves dominate; UP and DOWN are rare.
- **Look-ahead bias**: any accidental use of future data invalidates results.
- **Overfitting**: many parameters, limited truly independent samples.

---

## 2. Dataset

- **Source**: Yahoo Finance via `yfinance`.
- **Tickers**: AAPL, MSFT, NVDA, AMZN, GOOGL, TSLA, SPY (configurable).
- **Period**: 2018-01-01 to 2024-12-31 (≈7 years, ~1,750 trading days per ticker).
- **Features used**: Open, High, Low, Close, Adjusted Close, Volume.

### 2.1 Data Quality
- Adjusted Close accounts for dividends and stock splits.
- All price-based features use Adjusted Close to avoid spurious jumps.
- Missing/holiday dates are dropped; no forward-fill is applied to OHLCV to avoid leakage.

---

## 3. Feature Engineering

All features are computed using only *current and past* data (strictly backward-looking).

| Feature | Description |
|---|---|
| `return_1d`, `return_5d`, `return_10d`, `return_20d` | Fractional price changes |
| `log_return_1d` | Log-normal return (more stationary) |
| `volatility_{5,10,20}d` | Rolling std of daily log returns |
| `ma_ratio_{5,10,20,50}` | Adj Close / rolling mean (trend deviation) |
| `momentum_{5,10,20}d` | Rate-of-change over N days |
| `relative_volume` | Daily volume / 20-day avg volume |
| `log_volume` | Log-transformed volume |
| `high_low_spread` | (High−Low) / Adj Close |
| `close_open_return` | (Close−Open) / Open |
| `rsi_14` | RSI(14) scaled to [0,1] |

Total: **20 features** per time step.

### 3.1 Leakage Prevention
- **No future data in features**: all rolling windows use `.shift()` correctly.
- **Chronological split**: train 70% / val 15% / test 15% by calendar date.
- **Scaler fitted on training data only**, then applied to val and test.
- **Labels use future prices** (this is intentional — the label IS the target),
  but features at time `t` contain no data from `t+1` onwards.

---

## 4. Prediction Task

```
future_return[t] = (AdjClose[t+H] − AdjClose[t]) / AdjClose[t]

label[t] = UP      if future_return[t]  >  θ
           DOWN    if future_return[t]  < −θ
           NEUTRAL otherwise
```

- Default horizon `H = 5` days, threshold `θ = 0.01` (±1 %).
- **Three-class classification**: DOWN (0), NEUTRAL (1), UP (2).

### 4.1 Input Format
- Sliding windows of length `seq_len = 20`.
- Each sample: `X ∈ ℝ^{20×20}`, `y ∈ {0,1,2}`.

---

## 5. Model Architectures

### 5.1 Logistic Regression (Baseline)
- Input: flattened window `ℝ^{400}`.
- `C=1.0`, L2 regularisation, balanced class weights.
- Rationale: linear baseline; tests whether non-linearity is actually needed.

### 5.2 MLP (Baseline)
- 3 × (Linear → BatchNorm → ReLU → Dropout) blocks.
- No sequence modelling — treats the window as a flat vector.
- Rationale: non-linear baseline; ignores temporal ordering.

### 5.3 1D-CNN
- 3 convolutional blocks with kernel size 3, GlobalAvgPool.
- Captures local temporal patterns (momentum, reversal patterns).
- Translation-invariant within the window.

### 5.4 Vanilla RNN
- 2-layer Elman RNN, tanh activation.
- Known limitation: vanishing gradients for long dependencies.
- Included to demonstrate why LSTM was invented.

### 5.5 LSTM
- 2-layer LSTM, last hidden state → classification head.
- Gating mechanism handles longer-range dependencies.
- Often the strongest performer on financial time-series.

### 5.6 Transformer Encoder
- Input projection → Sinusoidal Positional Encoding → N × TransformerEncoderLayer.
- Mean pooling over the sequence dimension.
- Pre-LayerNorm (more stable training on small datasets).
- Attention allows attending to any past timestep regardless of distance.

---

## 6. Training Details

- **Loss**: CrossEntropyLoss with class weights (inverse frequency).
- **Optimiser**: AdamW (`lr=0.001`, `weight_decay=1e-4`).
- **Scheduler**: ReduceLROnPlateau (halve LR if val_loss plateaus for 5 epochs).
- **Early stopping**: patience = 15 epochs, best checkpoint saved.
- **Gradient clipping**: max-norm = 1.0 (prevents exploding gradients in RNN/LSTM).
- **Balanced sampling**: WeightedRandomSampler ensures each epoch sees ~equal class distribution.
- **Batch size**: 64.
- **Max epochs**: 100.

---

## 7. Evaluation

### 7.1 Prediction Metrics
| Metric | Why it matters |
|---|---|
| Accuracy | Overall fraction correct |
| Balanced Accuracy | Corrects for class imbalance |
| Macro-F1 | Average F1 across all 3 classes |
| Per-class Precision/Recall | Where does each model fail? |
| Confusion matrix | Qualitative error pattern |

### 7.2 Financial Metrics
| Metric | Definition |
|---|---|
| Cumulative Return | Final portfolio value − 1 |
| Annualised Sharpe | `√252 · mean(r) / std(r)` |
| Maximum Drawdown | Peak-to-trough loss |
| VaR (95%) | 5th percentile of daily returns |
| CVaR (95%) | Expected loss below VaR |
| Turnover | Avg absolute daily position change |
| Number of Trades | Position changes in test period |
| Excess Return | Strategy return − buy-and-hold |

### 7.3 Backtesting
- **Daily rebalancing**: prediction at close of day `t` → position held for 1 day.
- **Position mapping**: UP → long (+1), DOWN → short (−1) or cash (0), NEUTRAL → cash.
- **Transaction cost**: 0.1% per trade (round-trip 0.2%).
- **Benchmark**: buy-and-hold on the same ticker.

---

## 8. Expected Results and Hypotheses

### H1: Deep models outperform logistic regression on prediction metrics.
- Expected: LSTM and Transformer > MLP > CNN ≈ RNN > LogReg.
- Counter-hypothesis: with only 20 features and noisy data, the advantage may be small.

### H2: Better prediction accuracy → better financial performance.
- **This hypothesis is likely to be violated.**
- A model might be accurate but trade on small, transaction-cost-eating signals.
- The NEUTRAL class may absorb most true neutral days, making the model "accurate" but uninformative.

### H3: LSTM outperforms Vanilla RNN.
- Expected: yes, due to long-range dependencies and vanishing-gradient resistance.

### H4: Transformer underperforms LSTM on this dataset size.
- Possible: Transformer requires more data to learn useful attention patterns.
- On ~10,000 training samples (7 tickers × ~1,000 windows), Transformer may overfit.

---

## 9. Discussion Points

### 9.1 Why Accuracy Alone Is Insufficient
- A model that always predicts NEUTRAL is >50% accurate (due to class distribution)
  but earns 0 returns.
- Financial performance requires correct directional bets *at the right times*.
- Sharpe ratio captures whether returns are consistent (risk-adjusted).

### 9.2 Non-stationarity
- 2018–2024 includes COVID crash (2020), tech bull run (2020–21), rate-hike bear
  market (2022), and AI-driven rally (2023–24).
- A model trained on 2018–2021 enters the 2022 test set in a completely different
  regime — this is structural non-stationarity.
- Rolling retrain or regime-aware models are out of scope but are important extensions.

### 9.3 Class Imbalance
- With threshold=1%, roughly 30–40% of days are NEUTRAL.
- UP and DOWN are roughly balanced, but NEUTRAL dominates.
- Handled by: class weights in the loss, balanced sampling in the train loader.

### 9.4 Overfitting Risk
- Each ticker has ~1,050 training windows; 7 tickers = ~7,350 samples.
- LSTM with 128 hidden units × 2 layers has ~200K parameters.
- Early stopping and weight decay are critical; dropout prevents co-adaptation.

### 9.5 CNN vs RNN vs Transformer for Financial Data
- **CNN**: fast, captures local patterns, translation-invariant — good for chart patterns.
- **RNN**: sequential, captures order, but gradients vanish over long windows.
- **LSTM**: gated memory, theoretically captures long-range dependencies.
- **Transformer**: global attention, no inductive bias for sequential order,
  needs positional encoding and more data.
- For 20-day windows, the "memory" requirement is short — CNN and LSTM tend to perform
  similarly; Transformer may overfit.

---

## 10. Limitations and Future Work

1. **No alternative data** (news sentiment, earnings, macro indicators).
2. **Single-step prediction** only; no multi-step or probabilistic forecasting.
3. **Daily granularity** — intraday patterns are not captured.
4. **Static model** — no rolling retraining as market regime shifts.
5. **Simplified backtest** — no slippage, market impact, or liquidity constraints.
6. **Correlated tickers** — SPY and large-cap tech are highly correlated; effective
   sample size is smaller than total row count suggests.
7. **Transaction cost model** is proportional and symmetric; real costs are asymmetric.

---

## 11. Conclusion

StockTwin demonstrates that architectural complexity in deep learning does not
automatically translate into superior financial performance.  While LSTM and
Transformer models may achieve marginally better F1 scores, the improvements
in Sharpe ratio and maximum drawdown are often modest.

The key takeaway for practitioners:
- **Leakage-free evaluation is mandatory** — a model that "peeks" at future
  prices will look spectacular in backtesting and fail live.
- **Risk-adjusted metrics matter more than accuracy** for real trading systems.
- **Ensemble and regime-switching approaches** are more practically valuable
  than single-architecture deep learning alone.

---

*Generated by StockTwin — Deep Learning for Short-Term Stock Movement Prediction*
