"""
earnings_loader.py
------------------
Fetch upcoming earnings dates for a list of tickers using yfinance.

Priority per ticker:
  1. yf.Ticker(t).calendar["Earnings Date"] — list of dates; take min() of
     future dates → confirmed=True
  2. yf.Ticker(t).earnings_dates — DataFrame; filter index > today → confirmed=False
  3. If neither yields a future date → NaT, confirmed=False

Results are cached for 1 day (earnings dates get revised).
A 0.5s sleep is inserted between per-ticker requests to respect rate limits.

Public function:
    get_earnings_dates(tickers, cache_dir, force_refresh) -> pd.DataFrame
    Columns: ticker, next_earnings_date (datetime64, NaT if unknown),
             earnings_confirmed (bool)
"""

import json
import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_TTL_HOURS = 24
RATE_LIMIT_SLEEP = 0.5  # seconds between requests


def get_earnings_dates(
    tickers: list[str],
    cache_dir: str | Path = "cache/earnings",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return upcoming earnings dates for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols to look up.
    cache_dir : str | Path
        Directory to cache results. Each ticker cached as <TICKER>.json.
        Cache is considered stale after CACHE_TTL_HOURS (24h).
    force_refresh : bool
        Ignore cache and re-fetch all tickers.

    Returns
    -------
    pd.DataFrame with columns:
        ticker               - str
        next_earnings_date   - datetime64[ns] or NaT
        earnings_confirmed   - bool
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for ticker in tickers:
        result = _get_single(ticker, cache_dir, force_refresh)
        records.append(result)
        time.sleep(RATE_LIMIT_SLEEP)

    df = pd.DataFrame(records, columns=["ticker", "next_earnings_date", "earnings_confirmed"])
    df["next_earnings_date"] = pd.to_datetime(df["next_earnings_date"], utc=False, errors="coerce")
    df["next_earnings_date"] = df["next_earnings_date"].dt.tz_localize(None)
    return df


def _get_single(
    ticker: str,
    cache_dir: Path,
    force_refresh: bool,
) -> tuple:
    """Fetch (or load from cache) earnings date for one ticker."""
    cache_path = cache_dir / f"{ticker}.json"
    today = pd.Timestamp.today().normalize()

    if not force_refresh and cache_path.exists():
        cached = _load_cache(cache_path)
        if cached is not None:
            cached_date = pd.Timestamp(cached["fetched_date"])
            age_hours = (today - cached_date).total_seconds() / 3600
            if age_hours < CACHE_TTL_HOURS:
                logger.debug("Cache hit for %s (age %.1fh)", ticker, age_hours)
                raw = cached["next_earnings_date"]
                return (
                    ticker,
                    pd.NaT if raw is None else pd.Timestamp(raw),
                    bool(cached["earnings_confirmed"]),
                )

    next_date, confirmed = _fetch_from_yfinance(ticker, today)

    payload = {
        "ticker": ticker,
        "fetched_date": str(today.date()),
        "next_earnings_date": str(next_date.date()) if pd.notna(next_date) else None,
        "earnings_confirmed": confirmed,
    }
    try:
        cache_path.write_text(json.dumps(payload))
    except OSError as exc:
        logger.warning("Could not write cache for %s: %s", ticker, exc)

    return ticker, next_date, confirmed


def _fetch_from_yfinance(ticker: str, today: pd.Timestamp) -> tuple:
    """
    Attempt to get future earnings date from yfinance.
    Returns (next_date, confirmed). Wraps all errors.
    """
    try:
        yf_ticker = yf.Ticker(ticker)

        # Priority 1: calendar["Earnings Date"] — confirmed dates
        try:
            calendar = yf_ticker.calendar
            if isinstance(calendar, dict) and "Earnings Date" in calendar:
                dates = calendar["Earnings Date"]
                if not isinstance(dates, (list, tuple)):
                    dates = [dates]
                future = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) > today]
                if future:
                    return min(future), True
        except Exception:
            pass

        # Priority 2: earnings_dates DataFrame — estimated dates
        try:
            ed = yf_ticker.earnings_dates
            if ed is not None and not ed.empty:
                future_idx = ed.index[ed.index > today]
                if len(future_idx) > 0:
                    return future_idx.min(), False
        except Exception:
            pass

    except Exception as exc:
        logger.warning("Failed to fetch earnings dates for %s: %s", ticker, exc)

    return pd.NaT, False


def _load_cache(cache_path: Path) -> dict | None:
    try:
        return json.loads(cache_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
