
"""
app.py
------
Real-time stock forecasting dashboard.

- Auto-refreshes every N seconds (configurable in the sidebar)
- Pulls the latest intraday bars on every refresh
- Runs the trained LSTM+XGBoost ensemble to predict the next bar's move
- Shows a live candlestick chart, prediction card, and technical indicators
- Optionally fires an email alert when the predicted move crosses a threshold
"""

import os
import time
import logging

import streamlit as st
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from dotenv import load_dotenv

from src.data_fetcher import DataFetcher, is_market_open_us
from src.features import add_technical_indicators
from src.model import EnsembleForecaster
from src.alerts import send_email_alert, build_alert_message

load_dotenv()
logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="Real-Time Stock Forecaster", layout="wide", page_icon="📈")

MODEL_DIR = "models"

# ---------------- Sidebar controls ----------------
st.sidebar.title("⚙️ Settings")
ticker = st.sidebar.text_input("Ticker symbol", value="AAPL").upper().strip()
interval = st.sidebar.selectbox("Bar interval", ["1m", "2m", "5m", "15m"], index=0)
refresh_secs = st.sidebar.slider("Auto-refresh every (seconds)", 10, 120, 30)
alert_threshold = st.sidebar.slider("Alert threshold (% move)", 0.1, 5.0, 1.0, step=0.1)
enable_alerts = st.sidebar.checkbox("Enable email alerts", value=False)
auto_refresh_on = st.sidebar.checkbox("Auto-refresh enabled", value=True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data source: Yahoo Finance intraday bars (near-real-time, "
    "typically a few seconds to ~1-2 min delayed — not a paid tick feed)."
)

if auto_refresh_on:
    st_autorefresh(interval=refresh_secs * 1000, key="autorefresh")

st.title(f"📈 Real-Time Forecast: {ticker}")

model_ready = EnsembleForecaster.exists(MODEL_DIR, ticker)

if not model_ready:
    st.warning(
        f"No trained model found for **{ticker}**. Train one first:\n\n"
        f"```bash\npython train.py --tickers {ticker} --period 2y --epochs 25\n```"
    )
    st.stop()

# ---------------- Fetch live data ----------------
fetcher = DataFetcher(ticker, interval=interval)

try:
    with st.spinner("Fetching latest bars..."):
        raw = fetcher.fetch_intraday(period="5d" if interval != "1m" else "1d")
except Exception as e:  # noqa: BLE001
    st.error(f"Could not fetch live data for {ticker}: {e}")
    st.stop()

market_open = is_market_open_us()
status_col1, status_col2, status_col3 = st.columns(3)
status_col1.metric("Market status (US, approx.)", "🟢 Open" if market_open else "🔴 Closed")
status_col2.metric("Latest bar time", str(raw.index[-1]))
status_col3.metric("Bars loaded", len(raw))

# ---------------- Load model & predict ----------------
forecaster = EnsembleForecaster(model_dir=MODEL_DIR).load(ticker)

try:
    prediction = forecaster.predict_next_return(raw.reset_index())
except Exception as e:  # noqa: BLE001
    st.error(f"Prediction failed (likely not enough warm-up bars yet): {e}")
    st.stop()

# ---------------- Prediction card ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{prediction['last_close']:.2f}")
c2.metric(
    "Predicted next price",
    f"{prediction['predicted_price']:.2f}",
    delta=f"{prediction['predicted_return']*100:+.2f}%",
)
c3.metric("Direction", "⬆️ UP" if prediction["direction"] == "UP" else "⬇️ DOWN")
c4.metric("Model directional accuracy (backtest)",
          f"{forecaster.metrics.get('directional_accuracy', 0):.1%}")

move_pct = abs(prediction["predicted_return"] * 100)
if enable_alerts and move_pct >= alert_threshold:
    subject, body = build_alert_message(ticker, prediction, alert_threshold)
    sent = send_email_alert(subject, body)
    if sent:
        st.success(f"Alert email sent — predicted move {move_pct:.2f}% ≥ threshold {alert_threshold:.2f}%")
    else:
        st.info("Alert threshold crossed, but email not sent (check SMTP env vars in .env).")

# ---------------- Candlestick chart ----------------
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=raw.index, open=raw["open"], high=raw["high"],
    low=raw["low"], close=raw["close"], name=ticker,
))
fig.add_hline(
    y=prediction["predicted_price"], line_dash="dot", line_color="orange",
    annotation_text=f"Predicted next: {prediction['predicted_price']:.2f}",
)
fig.update_layout(
    height=500, xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=10, t=30, b=10),
    template="plotly_dark",
)
st.plotly_chart(fig, use_container_width=True)

# ---------------- Technical indicators table ----------------
with st.expander("📊 Latest technical indicators"):
    feats = add_technical_indicators(raw.reset_index())
    st.dataframe(feats.tail(10).set_index("datetime"), use_container_width=True)

with st.expander("🧠 Model backtest metrics"):
    st.json(forecaster.metrics)

st.caption(
    f"Last refreshed: {time.strftime('%Y-%m-%d %H:%M:%S')} · "
    f"Auto-refresh: {'on, every ' + str(refresh_secs) + 's' if auto_refresh_on else 'off'}"
)
st.caption(
    "⚠️ For educational purposes only. Not financial advice. Predictions are based on "
    "historical patterns and technical indicators, which do not guarantee future performance."
)
