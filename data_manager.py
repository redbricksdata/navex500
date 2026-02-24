"""
Nexus SP500 – Data Manager
Handles all external data fetching, caching, and normalisation for:
  yfinance (price/sectors), FRED (macro), and NewsAPI (news).
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests
import yfinance as yf
from cachetools import TTLCache
from fredapi import Fred
from loguru import logger

import config

# ── Logging setup ─────────────────────────────────────────────────────────────
logger.add(
    f"{config.LOG_DIR}/data_manager.log",
    rotation="10 MB",
    retention="7 days",
    level=config.LOG_LEVEL,
)

# ── In-memory caches ─────────────────────────────────────────────────────────
_price_cache: TTLCache = TTLCache(maxsize=16, ttl=config.CACHE_TTL_PRICE)
_macro_cache: TTLCache = TTLCache(maxsize=16, ttl=config.CACHE_TTL_MACRO)
_news_cache: TTLCache = TTLCache(maxsize=4, ttl=config.CACHE_TTL_NEWS)
_sector_cache: TTLCache = TTLCache(maxsize=4, ttl=config.CACHE_TTL_SECTORS)


# ═══════════════════════════════════════════════════════════════════════════════
#  YAHOO FINANCE – Price / VIX / Sector Data
# ═══════════════════════════════════════════════════════════════════════════════

class YFinanceClient:
    """Fetches daily OHLCV and quote data via yfinance (no API key needed)."""

    def fetch_daily(
        self,
        symbol: str = config.SP500_SYMBOL,
        period: str = "6mo",
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV bars for a symbol.

        Returns a DataFrame with columns: open, high, low, close, volume
        """
        cache_key = f"daily_{symbol}"
        if cache_key in _price_cache:
            logger.debug(f"Cache hit: {cache_key}")
            return _price_cache[cache_key]

        logger.info(f"Fetching daily data for {symbol} via yfinance …")
        df = yf.download(
            symbol,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )

        if df.empty:
            raise ValueError(f"yfinance returned no data for {symbol}")

        # Normalise column names to lowercase
        df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]

        # Ensure standard columns exist
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                raise ValueError(f"Missing expected column '{col}' in yfinance data")

        _price_cache[cache_key] = df
        logger.info(f"Loaded {len(df)} daily bars for {symbol}.")
        return df

    def fetch_vix(self) -> pd.DataFrame:
        """Fetch VIX proxy (VIXY) daily data."""
        return self.fetch_daily(symbol=config.VIX_SYMBOL)

    def fetch_sector_quotes(self) -> pd.DataFrame:
        """
        Fetch latest quote for each S&P 500 sector ETF.

        Returns
        -------
        pd.DataFrame with columns: symbol, sector, price, change, change_pct
        """
        cache_key = "sector_quotes"
        if cache_key in _sector_cache:
            logger.debug(f"Cache hit: {cache_key}")
            return _sector_cache[cache_key]

        logger.info("Fetching sector ETF quotes via yfinance …")
        symbols = list(config.SECTOR_ETFS.keys())
        rows = []

        for symbol in symbols:
            sector_name = config.SECTOR_ETFS[symbol]
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.fast_info
                price = info.get("lastPrice", 0.0)
                prev_close = info.get("previousClose", price)
                change = price - prev_close
                change_pct = (change / prev_close * 100) if prev_close else 0.0
                rows.append({
                    "symbol": symbol,
                    "sector": sector_name,
                    "price": round(price, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                })
            except Exception as e:
                logger.warning(f"Failed to fetch {symbol}: {e}")
                rows.append({
                    "symbol": symbol,
                    "sector": sector_name,
                    "price": 0.0,
                    "change": 0.0,
                    "change_pct": 0.0,
                })

        df = pd.DataFrame(rows)
        df.sort_values("change_pct", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)
        _sector_cache[cache_key] = df
        logger.info(f"Loaded quotes for {len(df)} sectors.")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
#  FRED – Macro-Economic Data
# ═══════════════════════════════════════════════════════════════════════════════

class FredClient:
    """Fetches macro indicators from the FRED API."""

    def __init__(self, api_key: str = config.FRED_API_KEY):
        if not api_key:
            raise ValueError("FRED_API_KEY is not set. Add it to your .env file.")
        self.fred = Fred(api_key=api_key)

    def _fetch_series(
        self,
        series_id: str,
        label: str,
        lookback_years: int = 2,
    ) -> pd.DataFrame:
        """Fetch a single FRED series with caching."""
        cache_key = f"fred_{series_id}"
        if cache_key in _macro_cache:
            logger.debug(f"Cache hit: {cache_key}")
            return _macro_cache[cache_key]

        start = datetime.now() - timedelta(days=365 * lookback_years)
        logger.info(f"Fetching FRED series {series_id} ({label}) …")
        series = self.fred.get_series(series_id, observation_start=start)
        df = series.to_frame(name=label)
        df.index.name = "date"
        _macro_cache[cache_key] = df
        logger.info(f"Loaded {len(df)} observations for {label}.")
        return df

    # ── public API ────────────────────────────────────────────────────────────

    def fetch_nonfarm_payrolls(self) -> pd.DataFrame:
        return self._fetch_series(
            config.FRED_SERIES["nonfarm_payrolls"],
            "nonfarm_payrolls",
        )

    def fetch_unemployment_rate(self) -> pd.DataFrame:
        return self._fetch_series(
            config.FRED_SERIES["unemployment_rate"],
            "unemployment_rate",
        )

    def fetch_fed_funds_rate(self) -> pd.DataFrame:
        return self._fetch_series(
            config.FRED_SERIES["fed_funds_rate"],
            "fed_funds_rate",
        )

    def fetch_all_macro(self) -> dict[str, pd.DataFrame]:
        """Convenience method – returns all macro series in one call."""
        return {
            "nonfarm_payrolls": self.fetch_nonfarm_payrolls(),
            "unemployment_rate": self.fetch_unemployment_rate(),
            "fed_funds_rate": self.fetch_fed_funds_rate(),
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  NEWS API – Headlines & Articles
# ═══════════════════════════════════════════════════════════════════════════════

class NewsClient:
    """Fetches financial headlines from NewsAPI.org."""

    def __init__(self, api_key: str = config.NEWS_API_KEY):
        if not api_key:
            raise ValueError("NEWS_API_KEY is not set. Add it to your .env file.")
        self.api_key = api_key
        self.base_url = config.NEWS_BASE_URL

    def fetch_articles(
        self,
        query: str = config.NEWS_QUERY,
        page_size: int = config.NEWS_PAGE_SIZE,
        from_days_ago: int = 3,
    ) -> pd.DataFrame:
        """
        Fetch recent articles matching the query.

        Returns
        -------
        pd.DataFrame with columns: title, description, source, url, published_at
        """
        cache_key = f"news_{query[:30]}"
        if cache_key in _news_cache:
            logger.debug(f"Cache hit: {cache_key}")
            return _news_cache[cache_key]

        from_date = (datetime.now() - timedelta(days=from_days_ago)).strftime("%Y-%m-%d")

        logger.info(f"Fetching news articles (q={query[:40]}…) …")
        params = {
            "q": query,
            "from": from_date,
            "sortBy": config.NEWS_SORT_BY,
            "pageSize": page_size,
            "language": "en",
            "apiKey": self.api_key,
        }
        resp = requests.get(self.base_url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "ok":
            raise ValueError(f"NewsAPI error: {data.get('message', 'unknown')}")

        articles = data.get("articles", [])
        if not articles:
            logger.warning("NewsAPI returned 0 articles.")
            return pd.DataFrame(
                columns=["title", "description", "source", "url", "published_at"]
            )

        rows = [
            {
                "title": a.get("title", ""),
                "description": a.get("description", ""),
                "source": a.get("source", {}).get("name", ""),
                "url": a.get("url", ""),
                "published_at": a.get("publishedAt", ""),
            }
            for a in articles
        ]
        df = pd.DataFrame(rows)
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
        df.sort_values("published_at", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)

        _news_cache[cache_key] = df
        logger.info(f"Loaded {len(df)} articles.")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
#  UNIFIED DATA MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class DataManager:
    """
    Single entry-point that orchestrates all data sources.

    Usage
    -----
    >>> dm = DataManager()
    >>> dataset = dm.fetch_initial_dataset()
    >>> print(dataset.keys())
    dict_keys(['sp500_daily', 'vix_daily', 'macro', 'news'])
    """

    def __init__(self):
        self.yf = YFinanceClient()
        self.fred = FredClient()
        self.news = NewsClient()
        logger.info("DataManager initialised – all API clients ready.")

    def fetch_initial_dataset(self) -> dict:
        """
        Pull the full initial dataset needed to boot the dashboard.

        Returns a dict with:
            sp500_daily     – pd.DataFrame  (daily OHLCV, ~125 bars)
            vix_daily       – pd.DataFrame  (VIX proxy daily)
            macro           – dict of pd.DataFrames (payrolls, unemployment, fed rate)
            news            – pd.DataFrame  (recent articles)
        """
        logger.info("═══ Fetching initial dataset ═══")
        dataset: dict = {}

        # 1. Price data (yfinance – no rate limits)
        dataset["sp500_daily"] = self.yf.fetch_daily()

        # 2. VIX
        dataset["vix_daily"] = self.yf.fetch_vix()

        # 3. Macro
        dataset["macro"] = self.fred.fetch_all_macro()

        # 4. News
        dataset["news"] = self.news.fetch_articles()

        logger.info("═══ Initial dataset loaded successfully ═══")
        self._log_summary(dataset)
        return dataset

    def refresh_price_data(self) -> dict:
        """Light refresh – re-fetch price & VIX daily."""
        return {
            "sp500_daily": self.yf.fetch_daily(),
            "vix_daily": self.yf.fetch_vix(),
        }

    def fetch_sectors(self) -> pd.DataFrame:
        """Fetch sector ETF heatmap data."""
        return self.yf.fetch_sector_quotes()

    def refresh_news(self) -> pd.DataFrame:
        """Re-fetch latest news articles."""
        return self.news.fetch_articles()

    @staticmethod
    def _log_summary(dataset: dict) -> None:
        sp_d = dataset["sp500_daily"]
        vix = dataset["vix_daily"]
        macro = dataset["macro"]
        news = dataset["news"]

        logger.info(
            f"SP500 daily : {len(sp_d)} bars | "
            f"{sp_d.index.min().date()} → {sp_d.index.max().date()}"
        )
        logger.info(f"VIX   daily : {len(vix)} bars")
        for name, mdf in macro.items():
            latest = mdf.iloc[-1].values[0]
            logger.info(f"FRED {name:20s}: {len(mdf)} obs | latest = {latest}")
        logger.info(f"News articles: {len(news)}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI quick-test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    dm = DataManager()
    data = dm.fetch_initial_dataset()

    print("\n── Dataset Summary ─────────────────────────────────")
    print(f"SP500 Daily  : {data['sp500_daily'].shape}")
    print(f"VIX Daily    : {data['vix_daily'].shape}")
    for k, v in data["macro"].items():
        print(f"FRED {k:20s}: {v.shape} | latest = {v.iloc[-1].values[0]}")
    print(f"News Articles: {data['news'].shape}")
    print("────────────────────────────────────────────────────\n")
    print(data["sp500_daily"].tail())
