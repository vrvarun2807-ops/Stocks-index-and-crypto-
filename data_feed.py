"""
Fetches OHLC data for a chosen asset + timeframe.

Timeframes: 1H, 2H, 1D, 1W
- 1H and Daily/Weekly are fetched natively from Yahoo Finance.
- 2H is not a native Yahoo interval, so it's built by resampling 1H bars.
- NSE equities are resampled anchored to the 9:15 AM session open so bars
  land on 9:15/11:15/13:15/15:15 IST. Crypto (24/7) resamples on plain
  clock boundaries since there's no session open to anchor to.
"""

import pandas as pd
import yfinance as yf

IST = "Asia/Kolkata"

# ---- Asset universe ----
STOCKS = {
    "Reliance Industries": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Infosys": "INFY.NS",
    "State Bank of India": "SBIN.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "Larsen & Toubro": "LT.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "HCL Technologies": "HCLTECH.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Axis Bank": "AXISBANK.NS",
    "Titan Company": "TITAN.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "Asian Paints": "ASIANPAINT.NS",
}

CRYPTO = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
}

INDEX = {
    "Nifty 50": "^NSEI",
}

ASSETS = {**INDEX, **STOCKS, **CRYPTO}

TIMEFRAMES = {
    "45 Minutes": dict(yf_interval="15m", period="60d", resample="45min"),
    "1 Hour": dict(yf_interval="60m", period="180d", resample=None),
    "2 Hours": dict(yf_interval="60m", period="180d", resample="2h"),
    "1 Day": dict(yf_interval="1d", period="3y", resample=None),
    "1 Week": dict(yf_interval="1wk", period="8y", resample=None),
}


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.rename(columns=str.lower)


def fetch_ohlc(asset_label: str, timeframe_label: str) -> pd.DataFrame:
    """Returns OHLC dataframe for the given asset + timeframe selection."""
    if asset_label not in ASSETS:
        raise ValueError(f"Unknown asset: {asset_label}")
    if timeframe_label not in TIMEFRAMES:
        raise ValueError(f"Unknown timeframe: {timeframe_label}")

    ticker = ASSETS[asset_label]
    is_crypto = asset_label in CRYPTO  # only crypto skips the 9:15 session-open anchor
    cfg = TIMEFRAMES[timeframe_label]

    raw = yf.download(ticker, period=cfg["period"], interval=cfg["yf_interval"], progress=False)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker} ({timeframe_label})")

    raw = _flatten_columns(raw)[["open", "high", "low", "close"]]

    if cfg["resample"] is None:
        return raw.dropna()

    if is_crypto:
        resampled = raw.resample(cfg["resample"]).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        )
    else:
        resampled = raw.resample(
            cfg["resample"], origin="start_day", offset="9h15min"
        ).agg({"open": "first", "high": "max", "low": "min", "close": "last"})

    return resampled.dropna(subset=["open", "high", "low", "close"])


def latest_ltp(asset_label: str) -> float:
    ticker = ASSETS[asset_label]
    raw = yf.download(ticker, period="1d", interval="1m", progress=False)
    raw = _flatten_columns(raw)
    if raw.empty:
        return float("nan")
    return float(raw["close"].iloc[-1])
