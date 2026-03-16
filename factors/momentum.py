"""
momentum.py
-----------
Compute the Jegadeesh & Titman (1993) 12-1 price momentum signal with
Barroso & Santa-Clara (2015) volatility scaling.

Signal construction:
  1. Raw signal  : return from t-252 to t-21 (12-month return skipping
                   most recent month). Uses ~21 trading days per month,
                   ~252 per year.
  2. Vol scaling : scale each stock's raw signal by (target_vol / lagged_vol)
                   where lagged_vol is 126-day realized annualized vol, capped
                   at 2x leverage. Dampens high-vol stocks, amplifies low-vol.
  3. Cross-sectional rank : at each date, convert to 0-1 percentile rank
                   across all stocks with valid signals.

Why skip the most recent month?
  Short-term reversal (Jegadeesh 1990): the most recent month tends to
  reverse, which dilutes the momentum signal. Excluding it improves IC.

Why vol-scale?
  Momentum crashes (Daniel & Moskowitz 2016): momentum loses badly in
  market rebounds. Vol-scaling reduces exposure when realized vol is high,
  which is precisely when crashes occur.

Public functions:
    compute_momentum(prices)   -> raw vol-scaled signal DataFrame
    rank_momentum(prices)      -> 0-1 percentile rank DataFrame

Both return: index=date, columns=ticker.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Trading-day approximations
DAYS_1M = 21       # 1 month  ≈ 21 trading days
DAYS_12M = 252     # 12 months ≈ 252 trading days
DAYS_VOL_WINDOW = 126  # 6-month realized vol window (B&SC 2015)

TARGET_VOL_ANNUAL = 0.12   # 12% annualized target vol
MAX_LEVERAGE = 2.0         # Cap vol-scaling multiplier at 2x
MIN_OBS = 200              # Minimum price observations required to compute signal


def compute_momentum(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute vol-scaled 12-1 momentum signal for each stock at each date.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.
        Expects at least 252 + 21 trading days of history per stock.

    Returns
    -------
    pd.DataFrame
        Vol-scaled momentum signal. Same shape as prices.
        NaN where insufficient history. Not yet cross-sectionally ranked.
    """
    # --- Step 1: Raw 12-1 return ---
    # Return from 252 trading days ago to 21 trading days ago
    # = (price[t-21] / price[t-252]) - 1
    price_skip = prices.shift(DAYS_1M)    # price as of 1 month ago (skip recent)
    price_year = prices.shift(DAYS_12M)   # price as of 12 months ago

    raw_momentum = price_skip / price_year - 1.0

    # --- Step 2: Realized volatility (lagged 126-day rolling) ---
    daily_returns = prices.pct_change()

    # shift(1) ensures we use LAGGED vol -- no look-ahead at date t
    realized_vol_daily = daily_returns.shift(1).rolling(
        window=DAYS_VOL_WINDOW,
        min_periods=int(DAYS_VOL_WINDOW * 0.8),  # Allow up to 20% missing days
    ).std()

    realized_vol_annual = realized_vol_daily * np.sqrt(252)

    # --- Step 3: Vol-scaling multiplier ---
    # multiplier = target_annual_vol / realized_annual_vol, capped at MAX_LEVERAGE
    # Where realized vol is 0 or NaN, set multiplier to NaN (no signal)
    with np.errstate(divide="ignore", invalid="ignore"):
        multiplier = TARGET_VOL_ANNUAL / realized_vol_annual

    multiplier = multiplier.clip(upper=MAX_LEVERAGE)

    # --- Step 4: Apply scaling ---
    scaled = raw_momentum * multiplier

    # Require minimum price history: zero out signals with fewer than MIN_OBS
    obs_count = prices.notna().cumsum()
    scaled = scaled.where(obs_count >= MIN_OBS)

    _log_coverage(raw_momentum, scaled)
    return scaled


def rank_momentum(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cross-sectional 0-1 percentile rank of the vol-scaled momentum
    signal at each date.

    Stocks with NaN signals are excluded from ranking at that date (they
    receive NaN rank). Rank is computed using method="average" to handle ties.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.

    Returns
    -------
    pd.DataFrame
        Percentile ranks in [0, 1]. Same index/columns as prices.
        NaN where signal was NaN.
    """
    signal = compute_momentum(prices)
    ranked = signal.rank(axis=1, pct=True, na_option="keep")
    return ranked


def _log_coverage(raw: pd.DataFrame, scaled: pd.DataFrame) -> None:
    """Log signal coverage statistics."""
    raw_valid = raw.notna().sum().sum()
    scaled_valid = scaled.notna().sum().sum()
    total = raw.size

    if total == 0:
        logger.warning("Momentum: no data in prices DataFrame.")
        return

    # Latest date coverage
    latest = scaled.iloc[-1].notna().sum()
    total_latest = scaled.shape[1]

    logger.info(
        "Momentum signal: %.1f%% cells have raw signal, %.1f%% have scaled signal. "
        "Latest date: %d/%d tickers with valid signal.",
        raw_valid / total * 100,
        scaled_valid / total * 100,
        latest,
        total_latest,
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
    from data.price_loader import get_prices

    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "UNH", "XOM"]
    prices = get_prices(tickers, start="2015-01-01", cache_dir="cache/prices")

    print(f"\nPrices shape: {prices.shape}")
    print(f"Date range: {prices.index.min().date()} to {prices.index.max().date()}")

    signal = compute_momentum(prices)
    ranked = rank_momentum(prices)

    print(f"\nMomentum signal (last 3 dates):")
    print(signal.tail(3).round(4).to_string())

    print(f"\nMomentum rank (last 3 dates):")
    print(ranked.tail(3).round(3).to_string())

    # Sanity check: latest cross-section
    latest = signal.iloc[-1].dropna().sort_values(ascending=False)
    print(f"\nLatest signal (top 5 / bottom 5):")
    print(pd.concat([latest.head(5), latest.tail(5)]).round(4))

    latest_rank = ranked.iloc[-1].dropna().sort_values(ascending=False)
    print(f"\nLatest rank (top 5 / bottom 5):")
    print(pd.concat([latest_rank.head(5), latest_rank.tail(5)]).round(3))
