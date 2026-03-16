"""
quality.py
----------
Compute the quality signal from fundamental data.

Signal: proxy/Total Assets, where the proxy varies by sector:
  - Financials  -> ROA  (Net Income / Total Assets)
  - Real Estate -> Revenue/A  (Total Revenue / Total Assets)
  - Others      -> GP/A  (Gross Profit / Total Assets, with fallbacks)

All numerators are stored in gp_to_assets regardless of type; the
quality_proxy_used column in fund_df records which was used.

Point-in-time construction (no look-ahead bias):
  For each stock at each date t, the value used is from the most recently
  available quarterly filing whose available_date <= t.

Cross-sectional ranking (within proxy groups):
  Tickers are ranked within their proxy group (GP_A, ROA, Revenue_A,
  OperatingIncome_A) so that, e.g., banks ranked by ROA aren't directly
  compared against manufacturers ranked by GP/A.  Within each group,
  ranks are 0-1 percentile.  If no proxy_map is available (backward
  compat / old cache), all tickers rank together.

Public functions:
    compute_quality(fund_df, prices)  -> raw signal DataFrame
    rank_quality(fund_df, prices)     -> 0-1 percentile rank DataFrame

Both return: index=date (matches prices.index), columns=tickers.
"""

import logging

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Minimum number of price dates before we start emitting quality signal.
MIN_PRICE_OBS = 20


def compute_quality(
    fund_df: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a point-in-time quality signal aligned to the price date index.

    For each ticker, uses pd.merge_asof to find the last available gp_to_assets
    as of each price date (i.e., available_date <= price date).

    Parameters
    ----------
    fund_df : pd.DataFrame
        Output of fundamental_loader.get_fundamentals(). Must have columns:
        ticker, available_date, gp_to_assets. Sorted by (ticker, available_date).
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.

    Returns
    -------
    pd.DataFrame
        quality value at each (date, ticker). Same index as prices.
        NaN where no fundamental data is available as of that date.
    """
    price_dates = prices.index.normalize()  # Ensure tz-naive date-only index

    # Validate fund_df
    required_cols = {"ticker", "available_date", "gp_to_assets"}
    missing = required_cols - set(fund_df.columns)
    if missing:
        raise ValueError(f"fund_df missing required columns: {missing}")

    fund_tickers = set(fund_df["ticker"].unique())
    price_tickers = list(prices.columns)

    # Tickers in prices but not in fundamentals (excluded sectors, ETFs, etc.)
    no_fundamentals = [t for t in price_tickers if t not in fund_tickers]
    if no_fundamentals:
        logger.info(
            "%d tickers have no fundamental data (will receive NaN quality signal): %s",
            len(no_fundamentals), no_fundamentals[:10],
        )

    date_df = pd.DataFrame({"date": price_dates.astype("datetime64[us]")})

    results = {}
    tickers_with_fund = [t for t in price_tickers if t in fund_tickers]

    for ticker in tqdm(tickers_with_fund, desc="Quality point-in-time join", unit="ticker"):
        fund_ticker = (
            fund_df[fund_df["ticker"] == ticker][["available_date", "gp_to_assets"]]
            .dropna(subset=["gp_to_assets"])
            .copy()
        )
        fund_ticker["available_date"] = fund_ticker["available_date"].astype("datetime64[us]")
        fund_ticker = (
            fund_ticker
            .sort_values("available_date")
            .drop_duplicates(subset="available_date", keep="last")
        )

        if fund_ticker.empty:
            continue

        merged = pd.merge_asof(
            date_df,
            fund_ticker,
            left_on="date",
            right_on="available_date",
            direction="backward",
        )

        # Apply minimum price obs guard
        ticker_prices = prices[ticker].dropna()
        if len(ticker_prices) > 0:
            first_valid_date = ticker_prices.index[min(MIN_PRICE_OBS - 1, len(ticker_prices) - 1)]
            merged.loc[merged["date"] < first_valid_date, "gp_to_assets"] = float("nan")

        results[ticker] = merged["gp_to_assets"].values

    quality_df = pd.DataFrame(results, index=prices.index)

    for ticker in no_fundamentals:
        quality_df[ticker] = float("nan")

    quality_df = quality_df.reindex(columns=prices.columns)

    _log_coverage(quality_df, prices)
    return quality_df


def _get_proxy_map(fund_df: pd.DataFrame) -> dict[str, str]:
    """
    Return {ticker: proxy_name} from the latest row per ticker.
    Returns {} if the column is absent (backward compat — callers treat
    an empty map as "rank all together").
    """
    if "quality_proxy_used" not in fund_df.columns:
        return {}
    return fund_df.groupby("ticker")["quality_proxy_used"].last().to_dict()


def _rank_within_groups(signal: pd.DataFrame, proxy_map: dict) -> pd.DataFrame:
    """
    Rank each ticker's quality signal as a percentile within its proxy group.

    Groups: GP_A, ROA, Revenue_A, OperatingIncome_A.
    Empty proxy_map → single-group ranking (backward compat).
    """
    if not proxy_map:
        return signal.rank(axis=1, pct=True, na_option="keep")

    # Build groups: proxy -> list of tickers
    groups: dict[str, list[str]] = {}
    for ticker in signal.columns:
        proxy = proxy_map.get(ticker, "GP_A")
        groups.setdefault(proxy, []).append(ticker)

    # Rank within each group and collect as {ticker: float64 array}
    arrays: dict[str, np.ndarray] = {}
    for proxy_tickers in groups.values():
        grp = signal[proxy_tickers]
        ranked_grp = grp.rank(axis=1, pct=True, na_option="keep")
        for ticker in proxy_tickers:
            arrays[ticker] = ranked_grp[ticker].to_numpy(dtype=np.float64, na_value=np.nan)

    # Reconstruct in original column order with explicit float64 dtype
    return pd.DataFrame(
        {ticker: arrays[ticker] for ticker in signal.columns},
        index=signal.index,
        dtype=np.float64,
    )


def rank_quality(
    fund_df: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute cross-sectional 0-1 percentile rank of the quality signal,
    ranked within proxy groups.

    Parameters
    ----------
    fund_df : pd.DataFrame
        Output of fundamental_loader.get_fundamentals().
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.

    Returns
    -------
    pd.DataFrame
        Percentile ranks in [0, 1]. Same index/columns as prices.
        NaN where quality signal is NaN.
    """
    signal = compute_quality(fund_df, prices)
    proxy_map = _get_proxy_map(fund_df)
    return _rank_within_groups(signal, proxy_map)


def _log_coverage(quality_df: pd.DataFrame, prices: pd.DataFrame) -> None:
    total_cells = quality_df.size
    valid_cells = quality_df.notna().sum().sum()
    latest = quality_df.iloc[-1].notna().sum()
    total_tickers = quality_df.shape[1]

    logger.info(
        "Quality signal: %.1f%% cells populated. Latest date: %d/%d tickers with valid signal.",
        valid_cells / total_cells * 100,
        latest,
        total_tickers,
    )


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.fundamental_loader import get_fundamentals
    from data.price_loader import get_prices

    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "UNH", "XOM"]

    prices = get_prices(tickers, start="2020-01-01", cache_dir="cache/prices")
    fund_df = get_fundamentals(tickers, source="yfinance", cache_dir="cache/fundamentals")

    print(f"\nPrices shape  : {prices.shape}")
    print(f"Fundamentals  : {fund_df.shape}")

    signal = compute_quality(fund_df, prices)
    ranked = rank_quality(fund_df, prices)

    print(f"\nQuality signal (last 3 dates):")
    print(signal.tail(3).round(4).to_string())

    print(f"\nQuality rank (last 3 dates):")
    print(ranked.tail(3).round(3).to_string())
