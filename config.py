"""
Nexus SP500 – Central Configuration
Loads API keys from .env and exposes all tunable parameters.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")
FRED_API_KEY = os.getenv("FRED_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")  # newsapi.org

# ── Market Symbols ────────────────────────────────────────────────────────────
SP500_SYMBOL = "^GSPC"        # S&P 500 Index (actual index, not ETF)
VIX_SYMBOL = "^VIX"           # CBOE Volatility Index (actual VIX)

# ── S&P 500 Sector ETFs (SPDR) ────────────────────────────────────────────────
SECTOR_ETFS = {
    "XLK": "Technology",
    "XLV": "Healthcare",
    "XLF": "Financials",
    "XLY": "Cons. Discretionary",
    "XLP": "Cons. Staples",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
    "XLC": "Communication",
}

# Approximate S&P 500 index weights per sector (Feb 2026, sum ≈ 100%)
# Source: S&P Dow Jones Indices — updated periodically
SECTOR_WEIGHTS = {
    "XLK": 31.5,   # Technology — largest by far
    "XLV": 12.0,   # Healthcare
    "XLF": 13.5,   # Financials
    "XLY": 10.0,   # Consumer Discretionary
    "XLP":  5.5,   # Consumer Staples
    "XLE":  3.5,   # Energy
    "XLI":  8.5,   # Industrials
    "XLB":  2.0,   # Materials — smallest
    "XLRE": 2.5,   # Real Estate
    "XLU":  2.5,   # Utilities
    "XLC":  8.5,   # Communication Services
}

CACHE_TTL_SECTORS = 900  # 15 min for sector data

# ── FRED Series IDs ───────────────────────────────────────────────────────────
FRED_SERIES = {
    "nonfarm_payrolls": "PAYEMS",        # Total Nonfarm Payrolls
    "unemployment_rate": "UNRATE",       # Unemployment Rate
    "fed_funds_rate": "FEDFUNDS",        # Effective Federal Funds Rate
}

# ── News API Settings ─────────────────────────────────────────────────────────
NEWS_BASE_URL = "https://newsapi.org/v2/everything"
NEWS_QUERY = "S&P 500 OR stock market OR federal reserve"
NEWS_PAGE_SIZE = 50
NEWS_SORT_BY = "publishedAt"

# ── Signal Weights (must sum to 1.0) ──────────────────────────────────────────
WEIGHT_TECHNICALS = 0.40
WEIGHT_MACRO = 0.30
WEIGHT_SENTIMENT = 0.30

# ── Technical Thresholds ──────────────────────────────────────────────────────
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
EMA_FAST = 12
EMA_SLOW = 26
EMA_LONG = 200

# ── Sentiment Thresholds ──────────────────────────────────────────────────────
SENTIMENT_BULLISH = 0.6
SENTIMENT_BEARISH = -0.6

# ── Cache TTL (seconds) ──────────────────────────────────────────────────────
CACHE_TTL_PRICE = 300        # 5 min for price data
CACHE_TTL_MACRO = 3600       # 1 hr  for macro data
CACHE_TTL_NEWS = 600         # 10 min for news

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
