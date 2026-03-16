"""
composite.py
------------
Combine momentum and quality rank signals into a composite score and assign
NYSE-style quintile labels.

Composite score:
  Weighted average: 65% momentum_rank + 35% quality_rank (both 0-1).
  Eligibility thresholds: momentum >= 0.0 (no floor), quality >= 0.2.
  Stocks failing either threshold receive NaN composite and are excluded from quintiles.
  Where one factor is unavailable (e.g., financial companies with no GP/A):
    - Only the available factor is used (still 0-1 scale, subject to its threshold).
  Where both are NaN: composite is NaN.

NYSE-style breakpoints:
  Quintile cutoffs (20/40/60/80th percentiles) are computed using only
  NYSE-listed stocks. Those breakpoints are then applied to all stocks.
  This is the Fama-French convention: NYSE breakpoints prevent the large
  number of small (NASDAQ) stocks from distorting the quintile boundaries.
  In the Russell 1000 context all stocks are large-cap, but the convention
  still concentrates the breakpoint sample in the most liquid names.

Quintile labels: 1 (bottom/worst) to 5 (top/best).

Public functions:
    compute_composite(momentum_rank, quality_rank)
        -> composite score DataFrame (0-1)

    assign_quintiles(composite_score, universe_df)
        -> quintile label DataFrame (1-5, NaN where score is NaN)

    latest_summary(composite_score, quintile_df, universe_df)
        -> clean single-date cross-section DataFrame for the screener
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_QUINTILES = 5
NYSE_EXCHANGES = {"NYSE", "Nyse Mkt Llc"}   # Matches values in universe_df["exchange"]

# Composite weighting and eligibility thresholds
MOMENTUM_WEIGHT = 0.65
QUALITY_WEIGHT = 0.35
MIN_MOMENTUM_SCORE = 0.0   # No momentum floor — all values pass
MIN_QUALITY_SCORE = 0.2    # Stocks below 20th-percentile quality get NaN composite


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------

def compute_composite(
    momentum_rank: pd.DataFrame,
    quality_rank: pd.DataFrame,
) -> pd.DataFrame:
    """
    Weighted composite of momentum (65%) and quality (35%) 0-1 percentile ranks.

    Eligibility thresholds (see module constants):
      - momentum_rank >= MIN_MOMENTUM_SCORE (0.0 — all stocks pass)
      - quality_rank  >= MIN_QUALITY_SCORE  (0.2 — bottom quintile excluded)
    Stocks failing either threshold get NaN composite and fall out of quintile assignment.

    Where one factor is NaN, the other factor's rank is used directly (subject to its threshold).
    Where both are NaN, the composite is NaN.

    Parameters
    ----------
    momentum_rank : pd.DataFrame
        Output of factors.momentum.rank_momentum(). index=date, columns=tickers.
    quality_rank : pd.DataFrame
        Output of factors.quality.rank_quality(). index=date, columns=tickers.

    Returns
    -------
    pd.DataFrame
        Composite score in [0, 1]. Same index/columns as momentum_rank.
    """
    # Align on shared index and columns
    shared_index = momentum_rank.index.intersection(quality_rank.index)
    shared_cols = momentum_rank.columns.intersection(quality_rank.columns)

    mom = momentum_rank.loc[shared_index, shared_cols]
    qual = quality_rank.loc[shared_index, shared_cols]

    # Stack into arrays for vectorized computation with NaN handling
    m = mom.values
    q = qual.values

    # Where both valid: weighted sum. Where one valid: use it directly.
    # Minimum score thresholds applied after — cells failing threshold → NaN.
    both_valid = ~np.isnan(m) & ~np.isnan(q)
    mom_only = ~np.isnan(m) & np.isnan(q)
    qual_only = np.isnan(m) & ~np.isnan(q)

    composite = np.full_like(m, np.nan)
    composite[both_valid] = m[both_valid] * MOMENTUM_WEIGHT + q[both_valid] * QUALITY_WEIGHT
    composite[mom_only] = m[mom_only]
    composite[qual_only] = q[qual_only]

    # Apply eligibility thresholds — stocks below either floor get NaN composite
    fails_threshold = (
        (both_valid & ((m < MIN_MOMENTUM_SCORE) | (q < MIN_QUALITY_SCORE)))
        | (mom_only & (m < MIN_MOMENTUM_SCORE))
        | (qual_only & (q < MIN_QUALITY_SCORE))
    )
    composite[fails_threshold] = np.nan

    composite_df = pd.DataFrame(composite, index=shared_index, columns=shared_cols)

    # Add any columns that were in momentum_rank but not quality_rank (and vice versa)
    for col in momentum_rank.columns.difference(shared_cols):
        composite_df[col] = momentum_rank[col]
    for col in quality_rank.columns.difference(shared_cols):
        composite_df[col] = quality_rank[col]

    composite_df = composite_df.reindex(columns=momentum_rank.columns)

    n_both = int(both_valid.sum())
    n_partial = int(mom_only.sum() + qual_only.sum())
    logger.info(
        "Composite: %d cells use both factors, %d use one factor only.",
        n_both, n_partial,
    )

    return composite_df


# ---------------------------------------------------------------------------
# NYSE-style quintile assignment
# ---------------------------------------------------------------------------

def assign_quintiles(
    composite_score: pd.DataFrame,
    universe_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Assign quintile labels (1=worst, 5=best) using NYSE-style breakpoints.

    Breakpoints (20/40/60/80th percentiles) are computed from NYSE-listed
    stocks only. Labels are applied to all stocks in composite_score.

    Parameters
    ----------
    composite_score : pd.DataFrame
        Output of compute_composite(). index=date, columns=tickers.
    universe_df : pd.DataFrame
        Output of data.universe.load_universe(). Must have 'ticker' and
        'exchange' columns.

    Returns
    -------
    pd.DataFrame
        Integer quintile labels 1-5. Same shape as composite_score.
        NaN where composite_score is NaN.
    """
    # Identify NYSE tickers available in our score matrix
    nyse_tickers = universe_df.loc[
        universe_df["exchange"].isin(NYSE_EXCHANGES), "ticker"
    ].tolist()
    nyse_in_scores = [t for t in nyse_tickers if t in composite_score.columns]

    if len(nyse_in_scores) < 50:
        logger.warning(
            "Only %d NYSE tickers in composite score. "
            "Falling back to full-universe breakpoints.",
            len(nyse_in_scores),
        )
        nyse_in_scores = composite_score.columns.tolist()

    logger.info(
        "NYSE-style breakpoints: computing on %d NYSE tickers, applying to %d total.",
        len(nyse_in_scores), composite_score.shape[1],
    )

    quintile_cuts = [0.2, 0.4, 0.6, 0.8]   # 4 cuts = 5 buckets
    quintiles = pd.DataFrame(np.nan, index=composite_score.index, columns=composite_score.columns)

    nyse_scores = composite_score[nyse_in_scores]

    for date, row in composite_score.iterrows():
        nyse_row = nyse_scores.loc[date].dropna()
        if len(nyse_row) < N_QUINTILES:
            continue   # Not enough data to form breakpoints

        # Compute breakpoints from NYSE subsample
        breakpoints = nyse_row.quantile(quintile_cuts).values

        # Assign labels to all stocks using those breakpoints
        valid = row.dropna()
        if valid.empty:
            continue

        labels = np.searchsorted(breakpoints, valid.values, side="left") + 1
        labels = np.clip(labels, 1, N_QUINTILES)
        quintiles.loc[date, valid.index] = labels

    return quintiles.infer_objects()


# ---------------------------------------------------------------------------
# Latest cross-section summary (for screener)
# ---------------------------------------------------------------------------

def latest_summary(
    composite_score: pd.DataFrame,
    momentum_rank: pd.DataFrame,
    quality_rank: pd.DataFrame,
    quintile_df: pd.DataFrame,
    universe_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a clean cross-sectional summary at the latest available date.

    Returns one row per stock, sorted by composite score descending.
    Used by the screener and for final factor review.

    Columns returned:
        ticker, company_name, sector, exchange,
        momentum_score, quality_score, composite_score,
        momentum_rank, quality_rank, composite_rank,
        quintile, market_value_usd
    """
    latest_date = composite_score.index.max()
    logger.info("Building latest summary for %s", latest_date.date())

    comp = composite_score.loc[latest_date]
    mom = momentum_rank.loc[latest_date] if latest_date in momentum_rank.index else pd.Series(dtype=float)
    qual = quality_rank.loc[latest_date] if latest_date in quality_rank.index else pd.Series(dtype=float)
    quin = quintile_df.loc[latest_date] if latest_date in quintile_df.index else pd.Series(dtype=float)

    summary = pd.DataFrame({
        "momentum_score": mom,
        "quality_score": qual,
        "composite_score": comp,
        "quintile": quin,
    })

    # Cross-sectional integer ranks (1 = lowest, N = highest)
    # Stored as float64 (1.0, 2.0, ...) — avoids fragile Int64 safe-cast
    # failures that occur with tied values at scale (>100 tickers).
    summary["momentum_rank"] = summary["momentum_score"].rank(na_option="keep", method="min")
    summary["quality_rank"] = summary["quality_score"].rank(na_option="keep", method="min")
    summary["composite_rank"] = summary["composite_score"].rank(na_option="keep", method="min")

    # Merge universe metadata
    meta = universe_df.set_index("ticker")[["company_name", "sector", "exchange", "market_value_usd"]]
    summary = summary.join(meta, how="left")

    summary.index.name = "ticker"
    summary = summary.reset_index()
    summary = summary.sort_values("composite_score", ascending=False).reset_index(drop=True)

    return summary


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
    from data.universe import load_universe
    from factors.momentum import rank_momentum
    from factors.quality import rank_quality

    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "UNH", "XOM"]

    universe_df = load_universe("russell1000.csv")
    universe_sub = universe_df[universe_df["ticker"].isin(tickers)].copy()

    prices = get_prices(tickers, start="2020-01-01", cache_dir="cache/prices")
    fund_df = get_fundamentals(tickers, source="yfinance", cache_dir="cache/fundamentals")

    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)

    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_sub)

    print(f"\nComposite score (last 3 dates):")
    print(composite.tail(3).round(3).to_string())

    print(f"\nQuintile labels (last 3 dates):")
    print(quintiles.tail(3).to_string())

    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_sub)
    print(f"\nLatest summary (sorted by composite score):")
    cols = ["ticker", "company_name", "momentum_score", "quality_score",
            "composite_score", "composite_rank", "quintile"]
    print(summary[cols].to_string(index=False))
