"""
Nexus SP500 – Technical Analysis Module
Computes RSI, MACD, EMAs, and a normalised technical score (-100 to +100).
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from loguru import logger

import config


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    series: pd.Series,
    fast: int = config.EMA_FAST,
    slow: int = config.EMA_SLOW,
    signal: int = 9,
) -> pd.DataFrame:
    """
    MACD indicator.

    Returns DataFrame with columns: macd_line, signal_line, histogram
    """
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd_line": macd_line,
        "signal_line": signal_line,
        "histogram": histogram,
    }, index=series.index)


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all technical indicators to a price DataFrame in-place.

    Expects columns: open, high, low, close, volume.
    Adds: ema_12, ema_26, ema_200, rsi_14, macd_line, signal_line, histogram.
    """
    close = df["close"]

    # EMAs
    df["ema_12"] = ema(close, config.EMA_FAST)
    df["ema_26"] = ema(close, config.EMA_SLOW)
    df["ema_200"] = ema(close, config.EMA_LONG)

    # RSI
    df["rsi_14"] = rsi(close)

    # MACD
    macd_df = macd(close)
    df["macd_line"] = macd_df["macd_line"]
    df["signal_line"] = macd_df["signal_line"]
    df["histogram"] = macd_df["histogram"]

    logger.debug(f"Added technicals to DataFrame ({len(df)} rows).")
    return df


def compute_technical_score(df: pd.DataFrame) -> float:
    """
    Compute a normalised technical score from -100 (strong sell) to +100
    (strong buy) based on the latest row of indicators.

    Scoring logic (each factor: -1, 0, or +1, then scaled):
      1. Price vs EMA-200       → trend direction
      2. EMA-12 vs EMA-26       → momentum crossover
      3. RSI zone               → overbought / oversold
      4. MACD histogram sign    → momentum strength

    Returns
    -------
    float in [-100, +100]
    """
    if df.empty:
        return 0.0

    latest = df.iloc[-1]
    signals: list[float] = []

    # 1. Price above/below EMA-200
    if pd.notna(latest.get("ema_200")):
        if latest["close"] > latest["ema_200"]:
            signals.append(1.0)
        elif latest["close"] < latest["ema_200"]:
            signals.append(-1.0)
        else:
            signals.append(0.0)

    # 2. EMA-12/26 crossover
    if pd.notna(latest.get("ema_12")) and pd.notna(latest.get("ema_26")):
        if latest["ema_12"] > latest["ema_26"]:
            signals.append(1.0)
        elif latest["ema_12"] < latest["ema_26"]:
            signals.append(-1.0)
        else:
            signals.append(0.0)

    # 3. RSI
    if pd.notna(latest.get("rsi_14")):
        rsi_val = latest["rsi_14"]
        if rsi_val < config.RSI_OVERSOLD:
            signals.append(1.0)   # oversold → bullish reversal
        elif rsi_val > config.RSI_OVERBOUGHT:
            signals.append(-1.0)  # overbought → bearish reversal
        else:
            # Linear scale: 50 → 0, 30 → +1, 70 → -1
            signals.append(round((50 - rsi_val) / 20, 2))

    # 4. MACD histogram
    if pd.notna(latest.get("histogram")):
        hist = latest["histogram"]
        if hist > 0:
            signals.append(1.0)
        elif hist < 0:
            signals.append(-1.0)
        else:
            signals.append(0.0)

    if not signals:
        return 0.0

    raw = sum(signals) / len(signals)  # normalised to [-1, +1]
    return round(raw * 100, 2)


def get_vix_trend(vix_df: pd.DataFrame, lookback: int = 5) -> float:
    """
    Assess VIX trend direction over `lookback` periods.

    Returns
    -------
    float in [-1, +1]:
        -1 = VIX rising sharply (bearish for equities)
        +1 = VIX falling sharply (bullish for equities)
    """
    if vix_df.empty or len(vix_df) < lookback:
        return 0.0

    recent = vix_df["close"].iloc[-lookback:]
    pct_change = (recent.iloc[-1] - recent.iloc[0]) / recent.iloc[0]

    # Clamp to [-1, +1], invert because rising VIX = bearish
    score = max(-1.0, min(1.0, -pct_change * 10))
    return round(score, 4)
