"""
Signal engine replicating the Pine Script v5 indicator:
"Nifty MA Channel + MACD + RSI + EMA Signals"

Logic mirrored 1:1:
- Channel: 34-period SMA of high / SMA of low
- MACD(12,26,9) on close, bullish/bearish = macd line above/below zero
- RSI(28), bullish/bearish = above/below level 50
- Small EMA(9), position vs channel bands
- 4 OR'd long conditions / 4 OR'd short conditions (channel break, MACD
  zero-cross, RSI 50-cross, EMA channel-cross — each paired with the other
  three conditions already being in the right state)
- Alternation filter: once a BUY fires, no further BUY until a SELL fires,
  and vice versa (posDir persists across bars)
"""

import pandas as pd
import numpy as np


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).mean()


def rsi_wilder(series: pd.Series, length: int) -> pd.Series:
    """Wilder's RSI — matches Pine Script's ta.rsi()."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series, fast: int, slow: int, signal: int):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_signals(
    df: pd.DataFrame,
    ma_length: int = 34,
    ma_type: str = "SMA",
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    rsi_length: int = 28,
    rsi_level: float = 50,
    small_ema_length: int = 9,
) -> pd.DataFrame:
    """
    df must have columns: open, high, low, close (datetime index, ascending).
    Returns df with all indicator columns + longCondition / shortCondition
    (booleans) + posDir (int: 1 long, -1 short, 0 flat) matching Pine state.
    """
    out = df.copy()

    ma_func = sma if ma_type == "SMA" else ema
    out["upperBand"] = ma_func(out["high"], ma_length)
    out["lowerBand"] = ma_func(out["low"], ma_length)

    macd_line, signal_line, hist = macd(out["close"], macd_fast, macd_slow, macd_signal)
    out["macdLine"] = macd_line
    out["signalLine"] = signal_line
    out["histLine"] = hist

    out["rsiValue"] = rsi_wilder(out["close"], rsi_length)
    out["smallEma"] = ema(out["close"], small_ema_length)

    # state conditions
    out["priceAboveBand"] = out["close"] > out["upperBand"]
    out["priceBelowBand"] = out["close"] < out["lowerBand"]
    out["macdBullish"] = out["macdLine"] > 0
    out["macdBearish"] = out["macdLine"] < 0
    out["rsiBullish"] = out["rsiValue"] > rsi_level
    out["rsiBearish"] = out["rsiValue"] < rsi_level
    out["emaAboveBand"] = out["smallEma"] > out["upperBand"]
    out["emaBelowBand"] = out["smallEma"] < out["lowerBand"]

    # crossover trigger events (this bar crosses, previous bar didn't)
    def crossover(a: pd.Series, b):
        b_series = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
        return (a > b_series) & (a.shift(1) <= b_series.shift(1))

    def crossunder(a: pd.Series, b):
        b_series = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
        return (a < b_series) & (a.shift(1) >= b_series.shift(1))

    out["priceCrossUp"] = crossover(out["close"], out["upperBand"])
    out["priceCrossDown"] = crossunder(out["close"], out["lowerBand"])
    out["macdCrossUp"] = crossover(out["macdLine"], 0)
    out["macdCrossDown"] = crossunder(out["macdLine"], 0)
    out["rsiCrossUp"] = crossover(out["rsiValue"], rsi_level)
    out["rsiCrossDown"] = crossunder(out["rsiValue"], rsi_level)
    out["emaCrossUp"] = crossover(out["smallEma"], out["upperBand"])
    out["emaCrossDown"] = crossunder(out["smallEma"], out["lowerBand"])

    # 4-way OR long / short raw conditions
    longCondA = out["priceCrossUp"] & out["macdBullish"] & out["rsiBullish"] & out["emaAboveBand"]
    longCondB = out["macdCrossUp"] & out["priceAboveBand"] & out["rsiBullish"] & out["emaAboveBand"]
    longCondC = out["rsiCrossUp"] & out["priceAboveBand"] & out["macdBullish"] & out["emaAboveBand"]
    longCondD = out["emaCrossUp"] & out["priceAboveBand"] & out["macdBullish"] & out["rsiBullish"]
    out["rawLong"] = longCondA | longCondB | longCondC | longCondD

    shortCondA = out["priceCrossDown"] & out["macdBearish"] & out["rsiBearish"] & out["emaBelowBand"]
    shortCondB = out["macdCrossDown"] & out["priceBelowBand"] & out["rsiBearish"] & out["emaBelowBand"]
    shortCondC = out["rsiCrossDown"] & out["priceBelowBand"] & out["macdBearish"] & out["emaBelowBand"]
    shortCondD = out["emaCrossDown"] & out["priceBelowBand"] & out["macdBearish"] & out["rsiBearish"]
    out["rawShort"] = shortCondA | shortCondB | shortCondC | shortCondD

    # alternation filter — must iterate bar by bar, state persists (var posDir)
    pos_dir = np.zeros(len(out), dtype=int)
    long_condition = np.zeros(len(out), dtype=bool)
    short_condition = np.zeros(len(out), dtype=bool)

    raw_long = out["rawLong"].to_numpy()
    raw_short = out["rawShort"].to_numpy()

    state = 0
    for i in range(len(out)):
        lc = bool(raw_long[i]) and state != 1
        sc = bool(raw_short[i]) and state != -1
        long_condition[i] = lc
        short_condition[i] = sc
        if lc:
            state = 1
        if sc:
            state = -1
        pos_dir[i] = state

    out["longCondition"] = long_condition
    out["shortCondition"] = short_condition
    out["posDir"] = pos_dir

    return out
