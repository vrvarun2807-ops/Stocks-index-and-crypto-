import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_feed import fetch_ohlc, ASSETS, STOCKS, CRYPTO, INDEX, TIMEFRAMES
from signals import compute_signals

st.set_page_config(page_title="Multi-Asset Trend Dashboard", layout="wide")

REFRESH_SECONDS = 60

st.markdown(
    "<h3 style='margin-bottom:0;'>Multi-Asset — MA Channel + MACD + RSI + EMA</h3>",
    unsafe_allow_html=True,
)

# ---- top controls: asset + timeframe toggles (main area, not buried in sidebar) ----
col_asset, col_tf = st.columns([2, 1])

with col_asset:
    group = st.radio("Universe", ["Index", "Top 20 Stocks", "Crypto"], horizontal=True, label_visibility="collapsed")
    group_map = {"Index": INDEX, "Top 20 Stocks": STOCKS, "Crypto": CRYPTO}
    options = list(group_map[group].keys())
    asset_label = st.selectbox("Asset", options, index=0)

with col_tf:
    tf_options = list(TIMEFRAMES.keys())
    default_tf = "45 Minutes" if group == "Index" else "2 Hours"
    timeframe_label = st.radio(
        "Timeframe", tf_options, index=tf_options.index(default_tf),
        horizontal=False,
    )

# ---- sidebar: indicator toggle / settings ----
with st.sidebar:
    st.header("Indicator settings")
    show_indicator = st.checkbox("Show indicator overlays", value=True)
    ma_length = st.number_input("Channel length", 5, 200, 34)
    ma_type = st.selectbox("Channel MA type", ["SMA", "EMA"], index=0)
    rsi_length = st.number_input("RSI length", 2, 100, 28)
    rsi_level = st.number_input("RSI level", 1, 99, 50)
    small_ema_length = st.number_input("Small EMA length", 2, 100, 9)
    auto_refresh = st.checkbox("Auto-refresh (60s)", value=True)


@st.cache_data(ttl=55)
def load_data(asset_label: str, timeframe_label: str):
    return fetch_ohlc(asset_label, timeframe_label)


try:
    raw = load_data(asset_label, timeframe_label)
except Exception as e:
    st.error(f"Data fetch failed for {asset_label} ({timeframe_label}): {e}")
    st.stop()

sig = compute_signals(
    raw,
    ma_length=ma_length,
    ma_type=ma_type,
    rsi_length=rsi_length,
    rsi_level=rsi_level,
    small_ema_length=small_ema_length,
)

last = sig.iloc[-1]
pos_label = {1: "LONG", -1: "SHORT", 0: "FLAT"}[int(last["posDir"])]
pos_color = {1: "green", -1: "red", 0: "gray"}[int(last["posDir"])]

c1, c2, c3 = st.columns(3)
c1.metric(f"{asset_label} — last close", f"{last['close']:.2f}")
c2.metric("RSI", f"{last['rsiValue']:.1f}")
c3.markdown(
    f"<div style='text-align:center;'><span style='background:{pos_color};"
    f"color:white;padding:6px 14px;border-radius:6px;font-weight:600;'>{pos_label}</span></div>",
    unsafe_allow_html=True,
)

recent_signals = sig[sig["longCondition"] | sig["shortCondition"]].tail(5)
if not recent_signals.empty:
    st.caption("Recent signals")
    for ts, row in recent_signals[::-1].iterrows():
        label = "BUY" if row["longCondition"] else "SELL"
        st.write(f"**{label}** — {ts.strftime('%d-%b %H:%M')} @ {row['close']:.2f}")

# ---- chart ----
rows = 3 if show_indicator else 1
row_heights = [0.55, 0.22, 0.23] if show_indicator else [1.0]

fig = make_subplots(
    rows=rows, cols=1, shared_xaxes=True, row_heights=row_heights, vertical_spacing=0.03,
)

fig.add_trace(
    go.Candlestick(
        x=sig.index, open=sig["open"], high=sig["high"], low=sig["low"], close=sig["close"],
        name=asset_label, increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ),
    row=1, col=1,
)

if show_indicator:
    fig.add_trace(go.Scatter(x=sig.index, y=sig["upperBand"], line=dict(color="teal", width=1.5), name="Upper band"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=sig["lowerBand"], line=dict(color="maroon", width=1.5), name="Lower band"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=sig["smallEma"], line=dict(color="orange", width=1), name="EMA"), row=1, col=1)

    buys = sig[sig["longCondition"]]
    sells = sig[sig["shortCondition"]]
    fig.add_trace(go.Scatter(x=buys.index, y=buys["low"] * 0.998, mode="markers", marker=dict(symbol="triangle-up", color="green", size=11), name="BUY"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells.index, y=sells["high"] * 1.002, mode="markers", marker=dict(symbol="triangle-down", color="red", size=11), name="SELL"), row=1, col=1)

    fig.add_trace(go.Scatter(x=sig.index, y=sig["macdLine"], line=dict(color="blue", width=1.2), name="MACD"), row=2, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=sig["signalLine"], line=dict(color="orange", width=1.2), name="Signal"), row=2, col=1)
    fig.add_trace(go.Bar(x=sig.index, y=sig["histLine"], name="Hist", marker_color="gray"), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", row=2, col=1)

    fig.add_trace(go.Scatter(x=sig.index, y=sig["rsiValue"], line=dict(color="purple", width=1.2), name="RSI"), row=3, col=1)
    fig.add_hline(y=rsi_level, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="lightgray", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="lightgray", row=3, col=1)

fig.update_layout(
    height=700 if show_indicator else 450,
    margin=dict(l=10, r=10, t=10, b=10),
    xaxis_rangeslider_visible=False, showlegend=False,
    template="plotly_white",
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    f"{asset_label} · {timeframe_label} · Data: Yahoo Finance. "
    f"Last updated {pd.Timestamp.now(tz='Asia/Kolkata').strftime('%H:%M:%S')} IST."
)

if auto_refresh:
    time.sleep(REFRESH_SECONDS)
    st.rerun()
