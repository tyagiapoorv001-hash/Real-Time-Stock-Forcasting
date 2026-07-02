"""
train.py
--------
Trains the LSTM + XGBoost ensemble for one or more tickers on daily
history, and saves the model artifacts to models/.

Usage:
    python train.py --tickers AAPL MSFT RELIANCE.NS --period 2y --epochs 25
"""

import argparse
import logging

from src.data_fetcher import DataFetcher
from src.model import EnsembleForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_ticker(ticker: str, period: str, epochs: int, model_dir: str):
    logger.info("Fetching history for %s (period=%s)...", ticker, period)
    fetcher = DataFetcher(ticker)
    history = fetcher.fetch_history(period=period, interval="1d")
    logger.info("Got %d rows. Training ensemble...", len(history))

    forecaster = EnsembleForecaster(model_dir=model_dir)
    metrics = forecaster.fit(history, epochs=epochs)
    forecaster.save(ticker)

    logger.info("Saved model for %s. Metrics: %s", ticker, metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train real-time stock forecasting models.")
    parser.add_argument("--tickers", nargs="+", required=True, help="e.g. AAPL MSFT RELIANCE.NS")
    parser.add_argument("--period", default="2y", help="History window for training (e.g. 1y, 2y, 5y)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    results = {}
    for ticker in args.tickers:
        try:
            results[ticker] = train_ticker(ticker, args.period, args.epochs, args.model_dir)
        except Exception as e:  # noqa: BLE001
            logger.error("Training failed for %s: %s", ticker, e)

    print("\n=== Training summary ===")
    for ticker, m in results.items():
        print(f"{ticker}: ensemble_rmse={m['ensemble_rmse']:.5f}  "
              f"directional_accuracy={m['directional_accuracy']:.2%}")


if __name__ == "__main__":
    main()
