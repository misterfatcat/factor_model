"""
factor_eval.py
--------------
Alphalens quintile factor analysis for momentum, quality, and composite.

Produces for each factor:
  - IC (Information Coefficient) summary: mean IC, t-stat, % positive
  - Mean return by quintile for 1d, 5d, 21d holding periods
  - Factor rank autocorrelation (decay)
  - Quintile turnover

Outputs saved to output/:
  - factor_eval_{name}_ic_summary.csv
  - factor_eval_{name}_quintile_returns.csv
  - factor_eval_{name}_autocorrelation.csv
  - factor_eval_summary.csv   <- combined IC table across all factors

Usage:
    python backtest/factor_eval.py

Or import and call:
    from backtest.factor_eval import run_all_factor_evals
    results = run_all_factor_evals(prices, fund_df, universe_df)
"""

import logging
import warnings
from pathlib import Path

import pandas as pd

import alphalens.performance as perf
import alphalens.utils as al_utils

logger = logging.getLogger(__name__)

# Holding periods for forward return computation
PERIODS = (1, 5, 21)   # 1-day, 1-week, 1-month

# Number of quantiles (5 = quintiles)
QUANTILES = 5

# Max fraction of factor data that can be NaN before alphalens errors
# Setting this high because quality signal has sparse history (yfinance)
MAX_LOSS = 0.50


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def run_factor_eval(
    factor_name: str,
    factor_wide: pd.DataFrame,
    prices: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """
    Run alphalens quintile analysis for one factor.

    Parameters
    ----------
    factor_name : str
        Label used in filenames and log output (e.g. "momentum").
    factor_wide : pd.DataFrame
        Factor values. index=DatetimeIndex, columns=tickers.
        Should be raw signal values, not percentile ranks -- alphalens
        does its own quintile bucketing.
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.
    output_dir : Path
        Directory where CSVs are saved.

    Returns
    -------
    dict with keys: "ic_summary", "quintile_returns", "autocorrelation"
        Each value is a DataFrame.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Convert wide factor to long MultiIndex Series ---
    # alphalens expects: pd.Series with MultiIndex(date, asset)
    factor_long = (
        factor_wide
        .stack()
        .dropna()
        .rename("factor")
    )
    factor_long.index.names = ["date", "asset"]

    # Align prices to factor dates only (reduces memory)
    factor_dates = factor_long.index.get_level_values("date").unique()
    prices_aligned = prices.loc[prices.index.isin(factor_dates)]

    logger.info(
        "[%s] Building factor data: %d observations across %d dates.",
        factor_name, len(factor_long), len(factor_dates),
    )

    # --- alphalens: compute forward returns and clean factor data ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            factor_data = al_utils.get_clean_factor_and_forward_returns(
                factor=factor_long,
                prices=prices,
                periods=PERIODS,
                quantiles=QUANTILES,
                max_loss=MAX_LOSS,
                filter_zscore=None,   # We handle winsorization upstream
            )
        except al_utils.MaxLossExceededError as e:
            logger.error(
                "[%s] Too much data lost in alphalens cleaning: %s. "
                "Try reducing date range or check factor coverage.",
                factor_name, e,
            )
            return {}

    n_obs = len(factor_data)
    logger.info("[%s] Factor data after cleaning: %d observations.", factor_name, n_obs)

    # --- IC analysis ---
    ic = perf.factor_information_coefficient(factor_data)
    ic_summary = _ic_summary_table(ic, factor_name)
    _save_csv(ic_summary, output_dir / f"factor_eval_{factor_name}_ic_summary.csv")

    # --- Mean return by quintile ---
    mean_ret, sem_ret = perf.mean_return_by_quantile(
        factor_data,
        by_date=False,
        by_group=False,
        demeaned=True,     # Demean: return of quintile minus cross-sectional mean
        group_adjust=False,
    )
    # Annualise daily returns for readability
    mean_ret_annual = mean_ret * 252
    quintile_returns = mean_ret_annual.copy()
    quintile_returns.index.name = "quintile"
    quintile_returns.columns = [f"{p}d_ann_return" for p in PERIODS]
    _save_csv(quintile_returns, output_dir / f"factor_eval_{factor_name}_quintile_returns.csv")

    # --- Factor rank autocorrelation (decay) ---
    autocorr = perf.factor_rank_autocorrelation(factor_data)
    autocorr_summary = pd.DataFrame({
        "mean_autocorrelation": [autocorr.mean()],
        "factor": [factor_name],
    })
    _save_csv(autocorr, output_dir / f"factor_eval_{factor_name}_autocorrelation.csv")

    # --- Print summary to console ---
    _print_factor_summary(factor_name, ic_summary, quintile_returns, autocorr)

    return {
        "ic_summary": ic_summary,
        "quintile_returns": quintile_returns,
        "autocorrelation": autocorr,
        "factor_data": factor_data,
    }


def _ic_summary_table(ic: pd.DataFrame, factor_name: str) -> pd.DataFrame:
    """Compute IC summary stats from the per-date IC DataFrame."""
    rows = []
    for period_col in ic.columns:
        ic_series = ic[period_col].dropna()
        if len(ic_series) < 2:
            continue
        from scipy import stats as scipy_stats
        t_stat, p_val = scipy_stats.ttest_1samp(ic_series, popmean=0)
        rows.append({
            "factor": factor_name,
            "period": period_col,
            "mean_ic": ic_series.mean(),
            "std_ic": ic_series.std(),
            "t_stat": t_stat,
            "p_value": p_val,
            "pct_positive": (ic_series > 0).mean(),
            "n_periods": len(ic_series),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Run all factors
# ---------------------------------------------------------------------------

def run_all_factor_evals(
    prices: pd.DataFrame,
    fund_df: pd.DataFrame,
    universe_df: pd.DataFrame,
    output_dir: str | Path = "output",
) -> dict:
    """
    Run alphalens analysis for momentum, quality, and composite signals.

    Uses raw vol-scaled momentum signal (not percentile rank) as the factor
    input so alphalens can form its own quintile buckets and measure
    monotonicity. Rank-normalised versions are used for the composite only.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history from price_loader.
    fund_df : pd.DataFrame
        Quarterly fundamentals from fundamental_loader.
    universe_df : pd.DataFrame
        Universe from load_universe().
    output_dir : str | Path
        Where to write output CSVs.

    Returns
    -------
    dict mapping factor name -> result dict from run_factor_eval()
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from factors.composite import compute_composite
    from factors.momentum import compute_momentum, rank_momentum
    from factors.quality import compute_quality, rank_quality

    output_dir = Path(output_dir)
    results = {}

    # --- Momentum ---
    logger.info("=== Evaluating momentum factor ===")
    mom_signal = compute_momentum(prices)
    results["momentum"] = run_factor_eval("momentum", mom_signal, prices, output_dir)

    # --- Quality ---
    logger.info("=== Evaluating quality factor ===")
    qual_signal = compute_quality(fund_df, prices)
    # Drop all-NaN rows (pre-fundamentals period) to reduce max_loss warnings
    qual_signal_trimmed = qual_signal.dropna(how="all")
    if not qual_signal_trimmed.empty:
        prices_trimmed = prices.loc[qual_signal_trimmed.index]
        results["quality"] = run_factor_eval("quality", qual_signal_trimmed, prices_trimmed, output_dir)
    else:
        logger.warning("Quality signal is entirely NaN -- skipping quality factor eval.")

    # --- Composite ---
    logger.info("=== Evaluating composite factor ===")
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    composite_trimmed = composite.dropna(how="all")
    if not composite_trimmed.empty:
        prices_trimmed = prices.loc[composite_trimmed.index]
        results["composite"] = run_factor_eval("composite", composite_trimmed, prices_trimmed, output_dir)

    # --- Combined IC summary ---
    ic_tables = [
        r["ic_summary"] for r in results.values()
        if r and "ic_summary" in r
    ]
    if ic_tables:
        combined_ic = pd.concat(ic_tables, ignore_index=True)
        _save_csv(combined_ic, output_dir / "factor_eval_summary.csv")
        print(f"\n{'='*60}")
        print("Combined IC Summary")
        print(f"{'='*60}")
        print(combined_ic.to_string(index=False))

    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path)
    logger.info("Saved: %s", path)


def _print_factor_summary(
    factor_name: str,
    ic_summary: pd.DataFrame,
    quintile_returns: pd.DataFrame,
    autocorr: pd.Series,
) -> None:
    print(f"\n{'='*55}")
    print(f"Factor Eval: {factor_name.upper()}")
    print(f"{'='*55}")

    if not ic_summary.empty:
        print("\nIC Summary:")
        cols = ["period", "mean_ic", "std_ic", "t_stat", "pct_positive", "n_periods"]
        print(ic_summary[cols].to_string(index=False, float_format="{:.4f}".format))

    if not quintile_returns.empty:
        print("\nMean Annualised Return by Quintile (demeaned):")
        print(quintile_returns.to_string(float_format="{:.4f}".format))

    mean_ac = autocorr.mean() if hasattr(autocorr, "mean") else float("nan")
    print(f"\nMean rank autocorrelation (1-period): {mean_ac:.4f}")
    print(f"{'='*55}")


# ---------------------------------------------------------------------------
# CLI entry point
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

    # For a proper evaluation we need a larger ticker set and longer history.
    # Use the full universe for real runs; 20 tickers here for a quick smoke test.
    universe_df = load_universe("russell1000.csv")
    tickers = universe_df["ticker"].head(20).tolist()
    ticker_sectors = dict(zip(universe_df["ticker"], universe_df["sector"]))

    prices = get_prices(tickers, start="2018-01-01", cache_dir="cache/prices")
    fund_df = get_fundamentals(
        tickers,
        source="simfin",
        cache_dir="cache/fundamentals",
        ticker_sectors=ticker_sectors,
    )

    results = run_all_factor_evals(
        prices=prices,
        fund_df=fund_df,
        universe_df=universe_df,
        output_dir="output",
    )

    print("\nDone. Output files written to output/")
