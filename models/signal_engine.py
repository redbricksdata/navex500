"""
Nexus SP500 – Signal Engine
Combines Technical, Macro, and Sentiment scores into a unified
entry-point signal with confluence validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd
from loguru import logger

import config
from models.technicals import (
    add_all_indicators,
    compute_technical_score,
    get_vix_trend,
)
from models.sentiment_engine import aggregate_sentiment


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"


@dataclass
class Signal:
    direction: Direction
    strength: float            # -100 to +100
    technical_score: float     # -100 to +100
    macro_score: float         # -100 to +100
    sentiment_score: float     # -100 to +100
    vix_trend: float           # -1 to +1
    confluence_count: int      # how many factors agree
    reasons: list[str]


# ═══════════════════════════════════════════════════════════════════════════════
#  MACRO SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def compute_macro_score(macro: dict[str, pd.DataFrame]) -> tuple[float, list[str]]:
    """
    Derive a macro score from FRED data.

    Logic:
        - Payrolls: month-over-month change → positive = bullish
        - Unemployment: rising = bearish, falling = bullish
        - Fed rate: rising = bearish (tightening), falling = bullish (easing)

    Returns (score in [-100, +100], list of reason strings)
    """
    signals: list[float] = []
    reasons: list[str] = []

    # ── Non-Farm Payrolls ─────────────────────────────────────────────────────
    nfp = macro.get("nonfarm_payrolls")
    if nfp is not None and len(nfp) >= 2:
        latest = nfp.iloc[-1].values[0]
        prev = nfp.iloc[-2].values[0]
        change = latest - prev
        if change > 0:
            signals.append(1.0)
            reasons.append(f"Payrolls +{change:.0f}K (expansionary)")
        elif change < 0:
            signals.append(-1.0)
            reasons.append(f"Payrolls {change:.0f}K (contractionary)")
        else:
            signals.append(0.0)
            reasons.append("Payrolls flat")

    # ── Unemployment Rate ─────────────────────────────────────────────────────
    unemp = macro.get("unemployment_rate")
    if unemp is not None and len(unemp) >= 2:
        latest = unemp.iloc[-1].values[0]
        prev = unemp.iloc[-2].values[0]
        delta = latest - prev
        if delta < 0:
            signals.append(1.0)
            reasons.append(f"Unemployment falling → {latest:.1f}%")
        elif delta > 0:
            signals.append(-1.0)
            reasons.append(f"Unemployment rising → {latest:.1f}%")
        else:
            signals.append(0.0)
            reasons.append(f"Unemployment steady at {latest:.1f}%")

    # ── Fed Funds Rate ────────────────────────────────────────────────────────
    fed = macro.get("fed_funds_rate")
    if fed is not None and len(fed) >= 2:
        latest = fed.iloc[-1].values[0]
        prev = fed.iloc[-2].values[0]
        delta = latest - prev
        if delta < 0:
            signals.append(1.0)
            reasons.append(f"Fed rate cut → {latest:.2f}% (dovish)")
        elif delta > 0:
            signals.append(-1.0)
            reasons.append(f"Fed rate hike → {latest:.2f}% (hawkish)")
        else:
            signals.append(0.0)
            reasons.append(f"Fed rate hold at {latest:.2f}%")

    if not signals:
        return 0.0, ["No macro data available"]

    raw = sum(signals) / len(signals)
    return round(raw * 100, 2), reasons


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT CALCULATOR
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_entry_point(
    price_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    macro: dict[str, pd.DataFrame],
    news_df: pd.DataFrame,
) -> Signal:
    """
    Core decision function. Suggests Long / Short / Neutral based on
    confluence of at least 3 data points.

    Confluence rules (each factor votes bullish / bearish / neutral):
        1. Technical score (RSI, MACD, EMA crossovers)
        2. VIX trend (falling VIX = bullish)
        3. Macro score (payrolls, unemployment, fed rate)
        4. Sentiment score (FinBERT aggregate)

    A signal fires only when ≥3 factors agree on direction.

    Parameters
    ----------
    price_df : pd.DataFrame  OHLCV with or without indicators (will be added).
    vix_df   : pd.DataFrame  VIX proxy OHLCV.
    macro    : dict           Output of FredClient.fetch_all_macro().
    news_df  : pd.DataFrame   Scored news (must have sentiment_score column).

    Returns
    -------
    Signal dataclass
    """
    reasons: list[str] = []

    # ── 1. Technicals ─────────────────────────────────────────────────────────
    if "ema_200" not in price_df.columns:
        price_df = add_all_indicators(price_df)

    tech_score = compute_technical_score(price_df)
    reasons.append(f"Technical score: {tech_score:+.1f}")

    # ── 2. VIX ────────────────────────────────────────────────────────────────
    vix_trend = get_vix_trend(vix_df)
    vix_score = vix_trend * 100  # scale to ±100
    reasons.append(f"VIX trend: {vix_trend:+.2f} ({'falling ✓' if vix_trend > 0 else 'rising ✗'})")

    # ── 3. Macro ──────────────────────────────────────────────────────────────
    macro_score, macro_reasons = compute_macro_score(macro)
    reasons.extend(macro_reasons)

    # ── 4. Sentiment ──────────────────────────────────────────────────────────
    raw_sentiment = aggregate_sentiment(news_df)
    sentiment_score = raw_sentiment * 100  # scale to ±100
    reasons.append(f"Sentiment: {raw_sentiment:+.4f}")

    # ── Weighted composite ────────────────────────────────────────────────────
    composite = (
        config.WEIGHT_TECHNICALS * tech_score
        + config.WEIGHT_MACRO * macro_score
        + config.WEIGHT_SENTIMENT * sentiment_score
    )

    # ── Confluence check ──────────────────────────────────────────────────────
    votes = {
        "technical": 1 if tech_score > 0 else (-1 if tech_score < 0 else 0),
        "vix": 1 if vix_trend > 0 else (-1 if vix_trend < 0 else 0),
        "macro": 1 if macro_score > 0 else (-1 if macro_score < 0 else 0),
        "sentiment": 1 if sentiment_score > 0 else (-1 if sentiment_score < 0 else 0),
    }

    bullish_count = sum(1 for v in votes.values() if v == 1)
    bearish_count = sum(1 for v in votes.values() if v == -1)

    if bullish_count >= 3:
        direction = Direction.LONG
        confluence = bullish_count
    elif bearish_count >= 3:
        direction = Direction.SHORT
        confluence = bearish_count
    else:
        direction = Direction.NEUTRAL
        confluence = max(bullish_count, bearish_count)

    strength = max(-100.0, min(100.0, round(composite, 2)))

    signal = Signal(
        direction=direction,
        strength=strength,
        technical_score=tech_score,
        macro_score=macro_score,
        sentiment_score=round(sentiment_score, 2),
        vix_trend=vix_trend,
        confluence_count=confluence,
        reasons=reasons,
    )

    logger.info(
        f"Signal: {signal.direction.value} | "
        f"Strength: {signal.strength:+.1f} | "
        f"Confluence: {signal.confluence_count}/4"
    )
    return signal
