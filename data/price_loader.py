"""
price_loader.py
---------------
Fetch and cache adjusted close prices for a list of tickers via yfinance.

Design decisions:
- Primary cache: Parquet file (cache/prices/prices.parquet). On a warm cache,
  loading 1000 tickers takes ~1 second vs 5+ minutes from Yahoo Finance.
- Freshness: cache is considered current if the latest date is within 2
  calendar days of today (handles weekends/holidays).
- yf.download() fetches all tickers in one batch -- much faster than looping.
  Falls back to per-ticker fetching (with manual rate limiting and exponential
  backoff retry) for any tickers that fail in the batch.
- NOTE: yfinance >= 1.2.0 uses curl_cffi for TLS fingerprinting and does NOT
  accept injected requests_cache sessions. The Parquet cache replaces that
  role -- once data is fetched once, yfinance is not called again until stale.
- Uses auto_adjust=True, references the 'Close' column (split+div adjusted).
  'Adj Close' no longer exists in newer yfinance.

Usage:
    from data.price_loader import get_prices
    prices = get_prices(tickers, start="2010-01-01", end="2024-12-31")
    # Returns: DataFrame, index=date, columns=ticker, values=adj close price
"""

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

logger = logging.getLogger(__name__)

# How long between per-ticker requests in the fallback loop (seconds).
# Keeps us well under Yahoo Finance's informal rate limit.
_RATE_LIMIT_SLEEP = 0.5   # 2 requests/sec

# Cache is "fresh" if latest stored date is within this many calendar days.
FRESHNESS_DAYS = 2

PRICES_FILE = "prices.parquet"
META_FILE = "prices_meta.json"


# ---------------------------------------------------------------------------
# Parquet helpers
# ---------------------------------------------------------------------------

def _parquet_path(cache_dir: Path) -> Path:
    return cache_dir / PRICES_FILE


def _meta_path(cache_dir: Path) -> Path:
    return cache_dir / META_FILE


def _save_prices(df: pd.DataFrame, cache_dir: Path, meta: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_parquet_path(cache_dir))
    with open(_meta_path(cache_dir), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(
        "Saved %d tickers x %d dates to %s",
        df.shape[1], df.shape[0], _parquet_path(cache_dir),
    )


def _load_cached_prices(
    cache_dir: Path,
    requested_tickers: list[str],
) -> pd.DataFrame | None:
    """
    Return cached prices if the file exists, is fresh, and contains all
    requested tickers. Returns None otherwise.
    """
    p = _parquet_path(cache_dir)
    if not p.exists():
        logger.info("No price cache found at %s -- will fetch.", p)
        return None

    df = pd.read_parquet(p)
    if df.empty:
        return None

    latest_date = df.index.max()
    days_old = (pd.Timestamp.today().normalize() - latest_date).days

    if days_old > FRESHNESS_DAYS:
        logger.info(
            "Cache is stale (latest: %s, %d days old) -- will re-fetch.",
            latest_date.date(), days_old,
        )
        return None

    missing = [t for t in requested_tickers if t not in df.columns]
    if missing:
        logger.info(
            "Cache missing %d requested tickers -- will re-fetch.",
            len(missing),
        )
        return None

    logger.info(
        "Using cached prices (latest: %s, %d days old, %d tickers).",
        latest_date.date(), days_old, df.shape[1],
    )
    return df


# ---------------------------------------------------------------------------
# Fetch logic
# ---------------------------------------------------------------------------

def _fetch_batch(
    tickers: list[str],
    start: str,
    end: str,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Fetch all tickers in a single yf.download() batch call.

    Returns
    -------
    prices : DataFrame (index=date, columns=ticker)
    failed : list of tickers that returned all-NaN or weren't in result
    """
    logger.info("Fetching %d tickers via yf.download() batch...", len(tickers))

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,   # Close = split+dividend adjusted price
        progress=False,
        threads=True,
    )

    if raw.empty:
        logger.warning("yf.download() returned an empty DataFrame.")
        return pd.DataFrame(), tickers

    # Multi-ticker: MultiIndex columns (field, ticker). Single: flat columns.
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        # Single-ticker fallback (shouldn't happen in normal use)
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    prices.index = pd.to_datetime(prices.index).tz_localize(None)

    # All-NaN columns = ticker that failed or was delisted
    all_nan_cols = prices.columns[prices.isna().all()].tolist()
    if all_nan_cols:
        logger.warning(
            "%d tickers returned all-NaN (delisted?): %s",
            len(all_nan_cols), all_nan_cols[:20],
        )
    prices = prices.drop(columns=all_nan_cols)

    # Any requested tickers not present in result at all
    missing = [t for t in tickers if t not in prices.columns]
    failed = list(set(all_nan_cols + missing))

    return prices, failed


def _fetch_single_with_retry(
    ticker: str,
    start: str,
    end: str,
    max_retries: int = 3,
) -> pd.Series | None:
    """
    Fetch one ticker with exponential backoff retry.
    Returns a named Series (index=date) or None on failure.
    """
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            t = yf.Ticker(ticker)
            hist = t.history(start=start, end=end, auto_adjust=True)
            if hist.empty:
                logger.warning("[%s] Empty history (attempt %d/%d).", ticker, attempt, max_retries)
                return None
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            return hist["Close"].rename(ticker)
        except Exception as exc:
            logger.warning(
                "[%s] Fetch failed (attempt %d/%d): %s", ticker, attempt, max_retries, exc
            )
            if attempt < max_retries:
                time.sleep(backoff)
                backoff *= 2   # 2s -> 4s -> 8s

    return None


def _fetch_fallback(
    failed_tickers: list[str],
    start: str,
    end: str,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Per-ticker fallback for any that failed in the batch.
    Includes a small sleep between requests to stay under rate limits.
    """
    results = []
    still_failed = []

    for ticker in tqdm(failed_tickers, desc="Fallback per-ticker fetch", unit="ticker"):
        series = _fetch_single_with_retry(ticker, start, end)
        if series is not None:
            results.append(series)
        else:
            still_failed.append(ticker)
        time.sleep(_RATE_LIMIT_SLEEP)

    if results:
        return pd.concat(results, axis=1), still_failed
    return pd.DataFrame(), still_failed


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def get_prices(
    tickers: list[str],
    start: str = "2010-01-01",
    end: str | None = None,
    cache_dir: str | Path = "cache/prices",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load adjusted close prices for a list of tickers.

    Checks local Parquet cache first. Fetches from Yahoo Finance (and updates
    cache) only when the cache is missing, stale, or incomplete.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols. Pass universe_df["ticker"].tolist() directly.
    start : str
        Start date 'YYYY-MM-DD'. Default '2010-01-01'.
    end : str | None
        End date. Defaults to today.
    cache_dir : str | Path
        Directory for Parquet files. Created if it doesn't exist.
    force_refresh : bool
        Bypass cache and re-fetch from Yahoo Finance.

    Returns
    -------
    pd.DataFrame
        index   : pd.DatetimeIndex (trading days, tz-naive)
        columns : ticker symbols
        values  : adjusted close prices (float, NaN where data unavailable)
    """
    cache_dir = Path(cache_dir)
    end = end or datetime.today().strftime("%Y-%m-%d")

    # --- Cache hit ---
    if not force_refresh:
        cached = _load_cached_prices(cache_dir, tickers)
        if cached is not None:
            return cached

    # --- Fetch ---
    prices, batch_failed = _fetch_batch(tickers, start, end)

    if batch_failed:
        logger.info(
            "%d tickers failed batch -- running per-ticker fallback.", len(batch_failed)
        )
        fallback_df, still_failed = _fetch_fallback(batch_failed, start, end)
        if not fallback_df.empty:
            prices = pd.concat([prices, fallback_df], axis=1)
    else:
        still_failed = []

    # Forward-fill gaps up to 5 trading days (holidays, early closes)
    prices = prices.sort_index().ffill(limit=5).dropna(how="all")

    # --- Persist ---
    meta = {
        "fetched_at": datetime.now().isoformat(),
        "start": start,
        "end": end,
        "tickers_requested": len(tickers),
        "tickers_fetched": len(prices.columns),
        "tickers_failed": len(still_failed),
        "failed_tickers": still_failed,
    }
    _save_prices(prices, cache_dir, meta)

    _print_summary(tickers, prices, still_failed)
    return prices


# ---------------------------------------------------------------------------
# Data quality summary
# ---------------------------------------------------------------------------

def _print_summary(
    requested: list[str],
    prices: pd.DataFrame,
    failed: list[str],
) -> None:
    total = len(requested)
    succeeded = len(prices.columns)
    start = prices.index.min().date() if not prices.empty else "N/A"
    end = prices.index.max().date() if not prices.empty else "N/A"
    coverage_pct = prices.notna().mean().mean() * 100

    print(f"\n{'='*50}")
    print("Price Data Quality Summary")
    print(f"{'='*50}")
    print(f"  Requested     : {total}")
    print(f"  Succeeded     : {succeeded}  ({succeeded/total*100:.1f}%)")
    print(f"  Failed        : {len(failed)}  ({len(failed)/total*100:.1f}%)")
    print(f"  Date range    : {start} -> {end}")
    print(f"  Cell coverage : {coverage_pct:.1f}%")
    if failed:
        print(f"  Failed tickers (first 20): {failed[:20]}")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    test_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "UNH", "XOM"]
    print(f"Fetching prices for {len(test_tickers)} tickers...")

    prices = get_prices(
        tickers=test_tickers,
        start="2020-01-01",
        cache_dir="cache/prices",
    )

    print(f"Shape: {prices.shape}")
    print(f"Date range: {prices.index.min().date()} to {prices.index.max().date()}")
    print(f"\nLast 3 rows:\n{prices.tail(3)}")
