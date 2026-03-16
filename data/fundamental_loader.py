"""
fundamental_loader.py
----------------------
Fetch and cache quarterly fundamentals for a list of tickers.

Two data sources:
  "simfin"   - SimFin bulk download. Full history (~2010+). Use for backtest.
               Requires SIMFIN_API_KEY env var (free at simfin.com).
               Uses actual SEC Publish Date as available_date -- more accurate
               than a fixed lag.
  "yfinance" - yfinance per-ticker. Last 4-5 quarters, no delay. Use for
               live screener. No API key needed.

Both sources return the same DataFrame schema so the rest of the codebase
doesn't care which was used.

Publication lag (look-ahead bias prevention):
  - SimFin: uses actual 'Publish Date' from the filing. If missing, falls
    back to Report Date + 90 days.
  - yfinance: always applies 90-day fixed lag (no filing date available).

Sector-aware quality proxy:
  The quality numerator varies by sector to avoid Financials/REIT reporting
  conventions that produce meaningless GP/A values.

  Sector            Proxy           Column used
  ----------------------------------------------------------------
  Financials        ROA             Net Income / Total Assets
  Real Estate       Revenue/A       Total Revenue / Total Assets
  All others        GP/A (primary)  Gross Profit / Total Assets
                    GP/A (computed) (Revenue - Cost of Revenue) / TA
                    OpIncome/A      Operating Income / Total Assets
                    EXCLUDED        No usable numerator found

Output DataFrame columns:
    ticker              str
    period_end          datetime  (quarter end / report date)
    available_date      datetime  (when the data was publicly available)
    gross_profit        float     (actual numerator value, regardless of proxy)
    total_assets        float
    gp_to_assets        float     (numerator / total_assets — proxy-agnostic)
    quality_proxy_used  str       ("GP_A", "ROA", "Revenue_A",
                                   "OperatingIncome_A")

Usage:
    from data.fundamental_loader import get_fundamentals

    # Backtest: full history from SimFin
    fund_hist = get_fundamentals(tickers, source="simfin")

    # Screener: current quarters from yfinance
    fund_live = get_fundamentals(
        tickers,
        source="yfinance",
        ticker_sectors={"JPM": "Financials", "AAPL": "Information Technology"},
    )
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

logger = logging.getLogger(__name__)

PUBLICATION_LAG_DAYS = 90   # Fixed fallback lag for yfinance or missing Publish Date
RATE_LIMIT_SLEEP = 0.5      # Seconds between yfinance per-ticker requests

# Separate cache files per source
_CACHE_FILES = {
    "simfin": "fundamentals_simfin.parquet",
    "yfinance": "fundamentals_yfinance.parquet",
}
_META_FILES = {
    "simfin": "fundamentals_simfin_meta.json",
    "yfinance": "fundamentals_yfinance_meta.json",
}
_FRESHNESS_DAYS = {
    "simfin": 7,    # SimFin bulk data: re-download weekly
    "yfinance": 30, # yfinance financials: re-fetch monthly
}

# Sectors that use a non-GP numerator
SECTOR_PROXY_MAP = {
    "Financials": "ROA",
    "Real Estate": "Revenue_A",
}


# ---------------------------------------------------------------------------
# Parquet cache helpers
# ---------------------------------------------------------------------------

def _parquet_path(cache_dir: Path, source: str) -> Path:
    return cache_dir / _CACHE_FILES[source]


def _meta_path(cache_dir: Path, source: str) -> Path:
    return cache_dir / _META_FILES[source]


def _save(df: pd.DataFrame, cache_dir: Path, source: str, meta: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_parquet_path(cache_dir, source), index=False)
    with open(_meta_path(cache_dir, source), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(
        "Saved %s fundamentals: %d rows, %d tickers -> %s",
        source, len(df), df["ticker"].nunique(), _parquet_path(cache_dir, source),
    )


def _load_cache(
    cache_dir: Path,
    source: str,
    requested_tickers: list[str],
) -> pd.DataFrame | None:
    """Return cached DataFrame or None if missing, stale, or incomplete."""
    p = _parquet_path(cache_dir, source)
    if not p.exists():
        logger.info("No %s fundamentals cache -- will fetch.", source)
        return None

    meta_p = _meta_path(cache_dir, source)
    if meta_p.exists():
        with open(meta_p) as f:
            meta = json.load(f)
        fetched_at = pd.Timestamp(meta.get("fetched_at", "2000-01-01"))
        days_old = (pd.Timestamp.today() - fetched_at).days
        if days_old > _FRESHNESS_DAYS[source]:
            logger.info(
                "%s fundamentals cache is %d days old (limit %d) -- re-fetching.",
                source, days_old, _FRESHNESS_DAYS[source],
            )
            return None

    df = pd.read_parquet(p)
    if df.empty:
        return None

    # Tickers that failed on the prior fetch are recorded in meta; treat them as
    # "accounted for" so we don't re-fetch the whole universe on every run.
    prior_failed: set[str] = set()
    if meta_p.exists():
        with open(meta_p) as f:
            meta_data = json.load(f)
        prior_failed = set(meta_data.get("failed_tickers", []))

    accounted_for = set(df["ticker"].values) | prior_failed
    missing = [t for t in requested_tickers if t not in accounted_for]
    if missing:
        logger.info(
            "%s cache missing %d tickers -- re-fetching.", source, len(missing)
        )
        return None

    # Backward compat: old caches lack quality_proxy_used
    if "quality_proxy_used" not in df.columns:
        logger.info(
            "Cache lacks 'quality_proxy_used' column -- filling with 'GP_A'. "
            "Run with --refresh to get proper sector-aware proxies."
        )
        df["quality_proxy_used"] = "GP_A"

    logger.info(
        "Using cached %s fundamentals (%d tickers, %d rows).",
        source, df["ticker"].nunique(), len(df),
    )
    return df


# ---------------------------------------------------------------------------
# Sector-aware quality proxy helpers
# ---------------------------------------------------------------------------

def _find_row(df: pd.DataFrame, keyword: str) -> pd.Series | None:
    """
    Case-insensitive row label search. Returns the first matching row as a
    Series, or None if not found.
    """
    matches = [i for i, n in enumerate(df.index) if keyword in str(n).lower()]
    if not matches:
        return None
    return df.iloc[matches[0]]


def _get_numerator_series(
    ticker: str,
    sector: str,
    income: pd.DataFrame,
    balance: pd.DataFrame,
) -> tuple[str, pd.Series | None]:
    """
    Return (proxy_name, series) based on sector-aware priority rules.

    proxy_name is one of: "GP_A", "ROA", "Revenue_A", "OperatingIncome_A",
    "EXCLUDED".
    series is the chosen numerator values aligned to income.columns (quarters).
    """
    if sector == "Financials":
        ni = _find_row(income, "net income")
        if ni is not None:
            return "ROA", ni
        logger.warning("[%s] Net Income not found -- EXCLUDED (Financials)", ticker)
        return "EXCLUDED", None

    if sector == "Real Estate":
        rev = _find_row(income, "total revenue")
        if rev is not None:
            return "Revenue_A", rev
        logger.warning("[%s] Total Revenue not found -- EXCLUDED (REIT)", ticker)
        return "EXCLUDED", None

    # All other sectors: GP first, then fallbacks
    gp = _find_row(income, "gross profit")
    if gp is not None:
        return "GP_A", gp

    # Computed GP = Revenue - Cost of Revenue
    rev = _find_row(income, "total revenue")
    cost = _find_row(income, "cost of revenue")
    if rev is not None and cost is not None:
        return "GP_A", rev - cost

    oi = _find_row(income, "operating income")
    if oi is not None:
        return "OperatingIncome_A", oi

    logger.warning("[%s] No suitable quality metric found -- EXCLUDED", ticker)
    return "EXCLUDED", None


# ---------------------------------------------------------------------------
# SimFin loader
# ---------------------------------------------------------------------------

# SimFin tickers occasionally differ from Yahoo Finance format.
# Map known differences: Yahoo format -> SimFin format.
_TICKER_TO_SIMFIN = {
    "BRK-B": "BRK.B",
    "BRK-A": "BRK.A",
    "BF-B": "BF.B",
    "BF-A": "BF.A",
}
_SIMFIN_TO_TICKER = {v: k for k, v in _TICKER_TO_SIMFIN.items()}


def _normalize_to_simfin(ticker: str) -> str:
    return _TICKER_TO_SIMFIN.get(ticker, ticker)


def _normalize_from_simfin(ticker: str) -> str:
    return _SIMFIN_TO_TICKER.get(ticker, ticker)


def _fetch_simfin(
    tickers: list[str],
    cache_dir: Path,
    ticker_sectors: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Download bulk quarterly income + balance data from SimFin and filter
    to the requested tickers.

    Returns (fund_df, succeeded_tickers, failed_tickers).

    Requires SIMFIN_API_KEY environment variable.
    SimFin caches bulk CSV files in cache_dir/simfin_raw/ and re-downloads
    every `refresh_days` days (controlled by _FRESHNESS_DAYS["simfin"]).
    """
    try:
        import simfin as sf
    except ImportError:
        raise ImportError("simfin package not installed. Run: uv pip install simfin")

    # Load .env from project root if present (works from any working directory)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent.parent / ".env")
    except ImportError:
        pass

    api_key = os.environ.get("SIMFIN_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "SIMFIN_API_KEY environment variable not set.\n"
            "Get a free key at https://simfin.com/data/access/api"
        )

    simfin_cache = cache_dir / "simfin_raw"
    simfin_cache.mkdir(parents=True, exist_ok=True)

    sf.set_api_key(api_key)
    sf.set_data_dir(str(simfin_cache))

    logger.info("Loading SimFin bulk income statements (quarterly, US)...")
    income_all = sf.load_income(
        variant="quarterly",
        market="us",
        refresh_days=_FRESHNESS_DAYS["simfin"],
    )

    logger.info("Loading SimFin bulk balance sheets (quarterly, US)...")
    balance_all = sf.load_balance(
        variant="quarterly",
        market="us",
        refresh_days=_FRESHNESS_DAYS["simfin"],
    )

    # Map requested tickers to SimFin format
    simfin_tickers = [_normalize_to_simfin(t) for t in tickers]
    ticker_map = dict(zip(simfin_tickers, tickers))  # simfin -> yahoo

    # Filter to our universe
    available_in_income = income_all.index.get_level_values("Ticker").unique()
    available_in_balance = balance_all.index.get_level_values("Ticker").unique()

    found = [t for t in simfin_tickers if t in available_in_income and t in available_in_balance]
    not_found = [ticker_map.get(t, t) for t in simfin_tickers if t not in found]

    if not_found:
        logger.warning(
            "%d tickers not found in SimFin data: %s", len(not_found), not_found[:20]
        )

    income_filtered = income_all.loc[income_all.index.get_level_values("Ticker").isin(found)]
    balance_filtered = balance_all.loc[balance_all.index.get_level_values("Ticker").isin(found)]

    if "Total Assets" not in balance_filtered.columns:
        raise ValueError(
            f"'Total Assets' not found in SimFin balance columns: {balance_filtered.columns.tolist()}"
        )

    # Build long-format output
    rows = []
    succeeded = []
    failed = list(not_found)

    _ticker_sectors = ticker_sectors or {}

    logger.info("Processing SimFin data for %d tickers...", len(found))
    for sf_ticker in tqdm(found, desc="Processing SimFin", unit="ticker"):
        yahoo_ticker = ticker_map.get(sf_ticker, sf_ticker)
        sector = _ticker_sectors.get(yahoo_ticker, "")
        try:
            inc = income_filtered.loc[sf_ticker]
            bal = balance_filtered.loc[sf_ticker]

            # Align on shared quarter dates
            shared_dates = inc.index.intersection(bal.index)
            if len(shared_dates) == 0:
                logger.warning("[%s] No shared quarter dates between income and balance.", yahoo_ticker)
                failed.append(yahoo_ticker)
                continue

            # SimFin uses title-case column names; map to a DataFrame with index as row labels
            # so _find_row can work the same way as the yfinance path.
            inc_T = inc.T   # columns=dates, index=metric names  -- actually inc is (dates x metrics)
            # inc is (report_date x columns); we need (metrics x report_date) for _find_row
            # _find_row expects a DataFrame where the index = metric names
            # inc already has dates as index, so transpose for row-search
            # But we process per report_date below, so build the income/balance as wide for lookup
            inc_wide = inc.T   # index=metric, columns=dates
            bal_wide = bal.T   # index=metric, columns=dates

            proxy_name, num_series = _get_numerator_series(
                yahoo_ticker, sector, inc_wide, bal_wide
            )

            if proxy_name == "EXCLUDED":
                failed.append(yahoo_ticker)
                continue

            ta_series_search = _find_row(bal_wide, "total assets")
            if ta_series_search is None:
                logger.warning("[%s] 'Total Assets' not found in SimFin balance.", yahoo_ticker)
                failed.append(yahoo_ticker)
                continue

            for report_date in shared_dates:
                num_val = num_series.get(report_date)
                ta = ta_series_search.get(report_date)

                if pd.isna(num_val) or pd.isna(ta) or ta == 0:
                    continue

                publish_date = inc.loc[report_date, "Publish Date"] if "Publish Date" in inc.columns else pd.NaT
                if pd.isna(publish_date):
                    available_date = pd.Timestamp(report_date) + pd.Timedelta(days=PUBLICATION_LAG_DAYS)
                else:
                    available_date = pd.Timestamp(publish_date)

                rows.append(
                    {
                        "ticker": yahoo_ticker,
                        "period_end": pd.Timestamp(report_date),
                        "available_date": available_date,
                        "gross_profit": float(num_val),
                        "total_assets": float(ta),
                        "gp_to_assets": float(num_val / ta),
                        "quality_proxy_used": proxy_name,
                    }
                )
            succeeded.append(yahoo_ticker)

        except Exception as exc:
            logger.warning("[%s] SimFin processing error: %s", yahoo_ticker, exc)
            failed.append(yahoo_ticker)

    return pd.DataFrame(rows), succeeded, failed


# ---------------------------------------------------------------------------
# yfinance loader
# ---------------------------------------------------------------------------

def _fetch_ticker_yf(ticker: str, sector: str = "") -> pd.DataFrame | None:
    """
    Fetch quarterly income + balance sheet for one ticker via yfinance.
    Applies a fixed 90-day publication lag.
    Returns a DataFrame or None on failure / exclusion.
    """
    try:
        t = yf.Ticker(ticker)

        income = t.quarterly_income_stmt
        balance = t.quarterly_balance_sheet

        if income is None or income.empty:
            logger.warning("[%s] Empty quarterly income statement.", ticker)
            return None
        if balance is None or balance.empty:
            logger.warning("[%s] Empty quarterly balance sheet.", ticker)
            return None

        # Determine quality numerator based on sector
        proxy_name, num_series = _get_numerator_series(ticker, sector, income, balance)

        if proxy_name == "EXCLUDED":
            return None

        ta_matches = [i for i, n in enumerate(balance.index) if "total assets" in str(n).lower()]
        if not ta_matches:
            logger.warning("[%s] 'Total Assets' not found in balance sheet.", ticker)
            return None

        ta_series = balance.iloc[ta_matches[0]]
        quarters = pd.to_datetime(income.columns).tz_localize(None)

        rows = []
        for qdate in quarters:
            num_val = num_series.get(qdate)
            ta = ta_series.get(qdate)

            if pd.isna(num_val) or pd.isna(ta) or ta == 0:
                continue

            rows.append(
                {
                    "ticker": ticker,
                    "period_end": qdate,
                    "available_date": qdate + pd.Timedelta(days=PUBLICATION_LAG_DAYS),
                    "gross_profit": float(num_val),
                    "total_assets": float(ta),
                    "gp_to_assets": float(num_val / ta),
                    "quality_proxy_used": proxy_name,
                }
            )

        return pd.DataFrame(rows) if rows else None

    except Exception as exc:
        logger.warning("[%s] yfinance fetch failed: %s", ticker, exc)
        return None


def _fetch_yfinance(
    tickers: list[str],
    ticker_sectors: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Fetch fundamentals for all tickers via yfinance with rate limiting."""
    results = []
    succeeded = []
    failed = []
    _ticker_sectors = ticker_sectors or {}

    for ticker in tqdm(tickers, desc="Fetching fundamentals (yfinance)", unit="ticker"):
        sector = _ticker_sectors.get(ticker, "")
        df = _fetch_ticker_yf(ticker, sector=sector)
        if df is not None and not df.empty:
            results.append(df)
            succeeded.append(ticker)
        else:
            failed.append(ticker)
        time.sleep(RATE_LIMIT_SLEEP)

    if not results:
        return pd.DataFrame(), [], tickers

    return pd.concat(results, ignore_index=True), succeeded, failed


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def get_fundamentals(
    tickers: list[str],
    source: str = "yfinance",
    cache_dir: str | Path = "cache/fundamentals",
    force_refresh: bool = False,
    ticker_sectors: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Load quarterly fundamentals for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols (Yahoo Finance format).
    source : str
        "simfin"   - Full history (~2010+). Requires SIMFIN_API_KEY env var.
                     Use for backtesting.
        "yfinance" - Last 4-5 quarters, no delay. No API key needed.
                     Use for live screener.
    cache_dir : str | Path
        Directory for Parquet caches. Separate file per source.
    force_refresh : bool
        Bypass cache and re-fetch.
    ticker_sectors : dict[str, str] | None
        Maps ticker -> GICS sector string (e.g. {"JPM": "Financials"}).
        Used to select the sector-appropriate quality proxy.
        If None or a ticker is absent, defaults to the GP/A proxy chain.

    Returns
    -------
    pd.DataFrame sorted by (ticker, available_date) with columns:
        ticker, period_end, available_date, gross_profit, total_assets,
        gp_to_assets, quality_proxy_used

    Use pd.merge_asof on available_date for point-in-time joins with prices.
    """
    if source not in ("simfin", "yfinance"):
        raise ValueError(f"source must be 'simfin' or 'yfinance', got: {source!r}")

    cache_dir = Path(cache_dir)

    # --- Cache hit ---
    if not force_refresh:
        cached = _load_cache(cache_dir, source, tickers)
        if cached is not None:
            return cached

    # --- Fetch ---
    logger.info("Fetching fundamentals via %s for %d tickers...", source, len(tickers))

    if source == "simfin":
        fund_df, succeeded, failed = _fetch_simfin(tickers, cache_dir, ticker_sectors)
    else:
        fund_df, succeeded, failed = _fetch_yfinance(tickers, ticker_sectors)

    if fund_df.empty:
        raise RuntimeError(
            f"No fundamental data returned from {source}. "
            "Check API key (SimFin) or network connectivity."
        )

    # Normalize date columns to tz-naive datetime64
    fund_df["period_end"] = pd.to_datetime(fund_df["period_end"]).dt.tz_localize(None)
    fund_df["available_date"] = pd.to_datetime(fund_df["available_date"]).dt.tz_localize(None)

    # Ensure quality_proxy_used column exists
    if "quality_proxy_used" not in fund_df.columns:
        fund_df["quality_proxy_used"] = "GP_A"

    fund_df = fund_df.sort_values(["ticker", "available_date"]).reset_index(drop=True)

    # --- Persist ---
    meta = {
        "fetched_at": datetime.now().isoformat(),
        "source": source,
        "tickers_requested": len(tickers),
        "tickers_succeeded": len(succeeded),
        "tickers_failed": len(failed),
        "failed_tickers": failed,
        "publication_lag_days": PUBLICATION_LAG_DAYS,
    }
    _save(fund_df, cache_dir, source, meta)

    _print_summary(source, tickers, succeeded, failed, fund_df)
    return fund_df


# ---------------------------------------------------------------------------
# Data quality summary
# ---------------------------------------------------------------------------

def _print_summary(
    source: str,
    requested: list[str],
    succeeded: list[str],
    failed: list[str],
    df: pd.DataFrame,
) -> None:
    total = len(requested)
    n_ok = len(succeeded)
    n_fail = len(failed)

    qpt = df.groupby("ticker")["period_end"].count()
    date_min = df["available_date"].min().date()
    date_max = df["available_date"].max().date()
    gp_a_valid = df["gp_to_assets"].notna().sum()

    print(f"\n{'='*55}")
    print(f"Fundamentals Quality Summary  [source: {source}]")
    print(f"{'='*55}")
    print(f"  Requested              : {total}")
    print(f"  Succeeded              : {n_ok}  ({n_ok/total*100:.1f}%)")
    print(f"  Failed                 : {n_fail}  ({n_fail/total*100:.1f}%)")
    print(f"  Total rows             : {len(df)}")
    print(f"  GP/A valid rows        : {gp_a_valid}  ({gp_a_valid/len(df)*100:.1f}%)")
    print(f"  Median quarters/ticker : {qpt.median():.0f}")
    print(f"  Available date range   : {date_min} -> {date_max}")
    if failed:
        print(f"  Failed (first 20)      : {failed[:20]}")

    # Proxy breakdown
    if "quality_proxy_used" in df.columns:
        proxy_counts = (
            df.drop_duplicates("ticker")["quality_proxy_used"].value_counts()
        )
        print(f"  Proxies used           :")
        for proxy, count in proxy_counts.items():
            print(f"    {proxy:<25} {count}")

    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    source = sys.argv[1] if len(sys.argv) > 1 else "yfinance"
    test_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM", "UNH", "V", "PG", "HD"]
    test_sectors = {
        "JPM": "Financials",
        "V": "Financials",
        "AAPL": "Information Technology",
        "MSFT": "Information Technology",
        "NVDA": "Information Technology",
        "AMZN": "Consumer Discretionary",
        "XOM": "Energy",
        "UNH": "Health Care",
        "PG": "Consumer Staples",
        "HD": "Consumer Discretionary",
    }

    print(f"Fetching fundamentals via {source} for {len(test_tickers)} tickers...")
    fund_df = get_fundamentals(
        tickers=test_tickers,
        source=source,
        cache_dir="cache/fundamentals",
        ticker_sectors=test_sectors,
    )

    print(f"Shape: {fund_df.shape}")
    print(f"\nSample rows (AAPL):")
    print(fund_df[fund_df["ticker"] == "AAPL"].tail(5).to_string(index=False))
    print(f"\nGP/A range: {fund_df['gp_to_assets'].min():.4f} to {fund_df['gp_to_assets'].max():.4f}")
