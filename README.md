# Real-Time Stock Forecasting Dashboard

Live intraday stock price forecasting using an **LSTM + XGBoost ensemble**,
served through an auto-refreshing **Streamlit** dashboard. Built as a
real-time extension of the batch stock-forecasting pipeline — instead of a
once-a-day retrain-and-report, this pulls fresh intraday bars every N
seconds and re-scores the model live.

## How it works

```
Yahoo Finance (intraday bars)
        │
        ▼
 data_fetcher.py  ──►  features.py (technical indicators)
        │                       │
        ▼                       ▼
   [warm-up window]      LSTM (sequence) + XGBoost (latest row)
                                 │
                        weighted ensemble → predicted next-bar return
                                 │
                                 ▼
                    Streamlit dashboard (auto-refresh every N sec)
                                 │
                                 ▼
                  optional email alert if move ≥ threshold
```

**Important note on "real-time":** this uses Yahoo Finance's free intraday
feed (1m/5m bars), which is *near*-real-time — typically a few seconds to a
couple of minutes behind the live tape depending on the exchange, not a true
tick-by-tick stream. For genuinely real-time/streaming data you'd swap
`DataFetcher.fetch_intraday()` for a paid provider (Polygon.io, Alpaca,
IEX Cloud, etc.) — nothing else in the pipeline needs to change.

## Project structure

```
realtime-stock-forecasting/
├── app.py                 # Streamlit dashboard (auto-refreshing)
├── train.py                # CLI: trains & saves models per ticker
├── src/
│   ├── data_fetcher.py     # Yahoo Finance intraday + history pulls
│   ├── features.py         # Technical indicators + sequence windowing
│   ├── model.py             # LSTM + XGBoost ensemble (fit/predict/save/load)
│   └── alerts.py            # Email alert on threshold breach
├── models/                  # Saved model artifacts (.keras, .joblib) per ticker
├── requirements.txt
├── Dockerfile
├── docker-compose.yml       # dashboard + nightly retrainer service
└── .env.example
```

## Setup

```bash
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 1. Train a model for a ticker

```bash
python train.py --tickers AAPL --period 2y --epochs 25
# multiple tickers at once:
python train.py --tickers AAPL MSFT RELIANCE.NS --period 2y --epochs 25
```

This pulls 2 years of daily history, engineers technical-indicator features,
trains the LSTM (sequence model) and XGBoost (tabular model), evaluates the
ensemble on a held-out test split, and saves everything to `models/`.

### 2. Run the live dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501`. In the sidebar:
- Enter the ticker (must match one you trained)
- Pick the intraday bar interval (1m/2m/5m/15m)
- Set auto-refresh interval and alert threshold

The dashboard re-fetches live bars and re-predicts on every refresh.

### 3. (Optional) Email alerts

Copy `.env.example` → `.env` and fill in SMTP credentials (Gmail app
password works well). Enable the "Enable email alerts" checkbox in the
sidebar — you'll get an email whenever the predicted move exceeds your
threshold.

## Docker deployment

```bash
docker compose up -d --build
```

This starts two services:
- `dashboard`: the Streamlit app on port 8501
- `retrainer`: retrains all configured tickers once every 24h so the model
  stays fresh without manual intervention

Edit the ticker list in `docker-compose.yml` under the `retrainer` service.

## Model details

- **Target**: next-bar return (`close[t+1] / close[t] - 1`), not raw price —
  keeps the target roughly stationary across tickers of different price scale.
- **Features**: SMA/EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic
  Oscillator, OBV, rolling volatility, log returns.
- **LSTM**: 2-layer (64→32 units) over a 30-bar sequence window.
- **XGBoost**: 300 trees, depth 5, on the latest single feature row.
- **Ensemble**: weighted average, 60% LSTM / 40% XGBoost (tune in `src/model.py`).
- **Evaluation**: RMSE, MAE, and directional accuracy on a held-out test split.

## Disclaimer

This is a portfolio/educational project. Predictions are based on historical
technical patterns and are **not financial advice**. Past performance and
backtest accuracy do not guarantee future results — do not trade real money
based on this tool's output.
