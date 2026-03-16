"""
portfolio_backtest.py
---------------------
Monthly-rebalancing equal-weighted long-only backtest of the top quintile
composite signal, using the bt library.

Two strategies are run:
  "TopQuintile"   - Equal-weight top quintile stocks, rebalanced monthly.
  "EqWeightUniverse" - Equal-weight all available stocks (benchmark).

Execution timing (no look-ahead):
  - Signal is computed at market close on the LAST day of month M.
  - Trades execute at open/close on the FIRST day of month M+1.
  - Implemented by shifting the signal DataFrame by 1 row (1 trading day)
    and running bt with RunMonthly(run_on_end_of_period=False), which
    fires on the first day of each new month.

Outputs saved to output/:
  tearsheet.html         - quantstats full HTML report
  backtest_returns.csv   - daily returns for top-quintile and benchmark
  backtest_stats.csv     - summary stats (Sharpe, CAGR, max drawdown, etc.)

Usage:
    python backtest/portfolio_backtest.py

Note on quality factor history:
  With yfinance source, quality signal only exists from ~2025. For a full
  multi-year backtest with composite signal, run get_fundamentals with
  source="simfin" first, then re-run this script.
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import bt
import quantstats as qs

logger = logging.getLogger(__name__)

STRATEGY_NAME = "TopQuintile"
BENCHMARK_NAME = "EqWeightUniverse"
SPY_BENCHMARK_NAME = "SPY"
TOP20_STRATEGY_NAME = "Top50"
TOP_QUINTILE = 5          # Quintile label to hold (1=worst, 5=best)
TOP_N_HOLDINGS = 50       # Number of stocks for top-N concentrated backtest
MIN_HOLDINGS = 5          # Don't rebalance if fewer than N stocks in top quintile
MIN_PRICE_PERIODS = 63    # Stock must have 3 months of history to be selected


# ---------------------------------------------------------------------------
# Signal preparation
# ---------------------------------------------------------------------------

def build_top_quintile_mask(
    quintile_df: pd.DataFrame,
    shift: int = 1,
) -> pd.DataFrame:
    """
    Build a boolean DataFrame: True where a stock is in the top quintile.

    Shifts signal by `shift` rows so that trades on day t use the signal
    computed at day t-1 (avoids same-bar look-ahead).

    Parameters
    ----------
    quintile_df : pd.DataFrame
        Quintile labels (1-5). index=date, columns=tickers.
    shift : int
        Number of trading days to lag signal. Default 1.

    Returns
    -------
    pd.DataFrame
        Boolean mask. Same shape as quintile_df.
    """
    mask = (quintile_df == TOP_QUINTILE).shift(shift).fillna(False).infer_objects(copy=False)
    return mask


def build_top_n_mask(
    composite_score: pd.DataFrame,
    n: int = TOP_N_HOLDINGS,
    shift: int = 1,
) -> pd.DataFrame:
    """
    Build a boolean DataFrame: True for the top N stocks by composite score.

    On each date, ranks all stocks by composite_score descending and selects
    the top N. Ties are broken by keeping the first N encountered (pandas default).
    Shifts signal by `shift` rows to avoid same-bar look-ahead.

    Parameters
    ----------
    composite_score : pd.DataFrame
        Composite scores (0-1). index=date, columns=tickers.
    n : int
        Number of top stocks to hold.
    shift : int
        Number of trading days to lag signal. Default 1.

    Returns
    -------
    pd.DataFrame
        Boolean mask. Same shape as composite_score.
    """
    def _row_mask(row: pd.Series) -> pd.Series:
        valid = row.dropna()
        if len(valid) < n:
            # If fewer than n stocks have scores, take all available
            return row.notna()
        threshold = valid.nlargest(n).min()
        return row >= threshold

    bool_df = composite_score.apply(_row_mask, axis=1)
    mask = bool_df.shift(shift).fillna(False).infer_objects(copy=False)
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# Build bt strategies
# ---------------------------------------------------------------------------

def _build_strategies(
    prices: pd.DataFrame,
    top_quintile_mask: pd.DataFrame,
) -> list:
    """
    Construct bt Strategy objects for top-quintile and equal-weight benchmark.
    """
    # --- Top quintile strategy ---
    top_q = bt.Strategy(
        STRATEGY_NAME,
        [
            bt.algos.RunMonthly(run_on_end_of_period=False),  # First day of each month
            bt.algos.SelectWhere(top_quintile_mask),
            bt.algos.SelectHasData(
                lookback=pd.DateOffset(months=4),
                min_count=MIN_PRICE_PERIODS,
            ),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    # --- Equal-weight benchmark ---
    all_stocks_mask = prices.notna()   # True where price data exists
    eq_weight = bt.Strategy(
        BENCHMARK_NAME,
        [
            bt.algos.RunMonthly(run_on_end_of_period=False),
            bt.algos.SelectWhere(all_stocks_mask),
            bt.algos.SelectHasData(
                lookback=pd.DateOffset(months=4),
                min_count=MIN_PRICE_PERIODS,
            ),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    return [top_q, eq_weight]


# ---------------------------------------------------------------------------
# Run backtest
# ---------------------------------------------------------------------------

def run_backtest(
    prices: pd.DataFrame,
    composite_score: pd.DataFrame,
    quintile_df: pd.DataFrame,
):
    """
    Run the top-quintile and equal-weight benchmark backtests.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.
    composite_score : pd.DataFrame
        Composite scores (0-1). Same shape as prices.
    quintile_df : pd.DataFrame
        Quintile labels (1-5). Same shape as prices.

    Returns
    -------
    bt.Result
    """
    # Align all DataFrames to the same index/columns
    shared_index = prices.index.intersection(quintile_df.index)
    shared_cols = prices.columns.intersection(quintile_df.columns)
    prices_aligned = prices.loc[shared_index, shared_cols]
    quintile_aligned = quintile_df.loc[shared_index, shared_cols]

    # Drop dates before any quintile signal exists
    first_signal_date = quintile_aligned.notna().any(axis=1).idxmax()
    prices_aligned = prices_aligned.loc[first_signal_date:]
    quintile_aligned = quintile_aligned.loc[first_signal_date:]

    logger.info(
        "Backtest period: %s to %s | %d tickers",
        prices_aligned.index.min().date(),
        prices_aligned.index.max().date(),
        len(shared_cols),
    )

    # Build signal mask (shifted by 1 day)
    top_mask = build_top_quintile_mask(quintile_aligned, shift=1)

    # Sanity check: how many stocks in top quintile on average?
    avg_holdings = top_mask.sum(axis=1).replace(0, np.nan).mean()
    logger.info("Average top-quintile holdings per rebalance: %.0f stocks", avg_holdings)
    if avg_holdings < MIN_HOLDINGS:
        logger.warning(
            "Average holdings (%.0f) is below MIN_HOLDINGS (%d). "
            "Consider expanding the universe or reducing quintile threshold.",
            avg_holdings, MIN_HOLDINGS,
        )

    # Build bt data feed and strategies
    strategies = _build_strategies(prices_aligned, top_mask)

    logger.info("Running bt backtest...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bt.run(
            *[bt.Backtest(s, prices_aligned) for s in strategies]
        )

    return result


# ---------------------------------------------------------------------------
# Top-N concentrated backtest
# ---------------------------------------------------------------------------

def run_backtest_top_n(
    prices: pd.DataFrame,
    composite_score: pd.DataFrame,
    n: int = TOP_N_HOLDINGS,
):
    """
    Run a concentrated equal-weight backtest on the top N stocks by composite score.

    Uses the same no-look-ahead signal shift (1 day) and monthly rebalancing
    as the top-quintile backtest. Results are saved with a '_t50' suffix.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices. index=DatetimeIndex, columns=tickers.
    composite_score : pd.DataFrame
        Composite scores (0-1). Same shape as prices.
    n : int
        Number of top stocks to hold. Default 50.

    Returns
    -------
    bt.Result
    """
    # Align DataFrames
    shared_index = prices.index.intersection(composite_score.index)
    shared_cols = prices.columns.intersection(composite_score.columns)
    prices_aligned = prices.loc[shared_index, shared_cols]
    score_aligned = composite_score.loc[shared_index, shared_cols]

    # Drop dates before any composite signal exists
    first_signal_date = score_aligned.notna().any(axis=1).idxmax()
    prices_aligned = prices_aligned.loc[first_signal_date:]
    score_aligned = score_aligned.loc[first_signal_date:]

    logger.info(
        "Top-%d backtest period: %s to %s | %d tickers",
        n,
        prices_aligned.index.min().date(),
        prices_aligned.index.max().date(),
        len(shared_cols),
    )

    top_mask = build_top_n_mask(score_aligned, n=n, shift=1)

    avg_holdings = top_mask.sum(axis=1).replace(0, np.nan).mean()
    logger.info("Average top-%d holdings per rebalance: %.0f stocks", n, avg_holdings)

    top_n_strategy = bt.Strategy(
        TOP20_STRATEGY_NAME,
        [
            bt.algos.RunMonthly(run_on_end_of_period=False),
            bt.algos.SelectWhere(top_mask),
            bt.algos.SelectHasData(
                lookback=pd.DateOffset(months=4),
                min_count=MIN_PRICE_PERIODS,
            ),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    eq_weight = bt.Strategy(
        BENCHMARK_NAME,
        [
            bt.algos.RunMonthly(run_on_end_of_period=False),
            bt.algos.SelectWhere(prices_aligned.notna()),
            bt.algos.SelectHasData(
                lookback=pd.DateOffset(months=4),
                min_count=MIN_PRICE_PERIODS,
            ),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    logger.info("Running Top-%d bt backtest...", n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bt.run(
            *[bt.Backtest(s, prices_aligned) for s in [top_n_strategy, eq_weight]]
        )

    return result


# ---------------------------------------------------------------------------
# Performance reporting
# ---------------------------------------------------------------------------

def _fetch_spy_returns(start_date, end_date) -> pd.Series:
    """Fetch SPY daily returns for the backtest period."""
    import yfinance as yf
    spy = yf.download("SPY", start=start_date, end=end_date, auto_adjust=True, progress=False)
    closes = spy["Close"].squeeze()
    returns = closes.pct_change().dropna()
    returns.name = SPY_BENCHMARK_NAME
    return returns


def generate_report(
    result,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Save quantstats HTML tearsheet and performance stats CSV.

    Parameters
    ----------
    result : bt.Result
        Output of run_backtest().
    output_dir : Path
        Directory to write output files.

    Returns
    -------
    pd.DataFrame
        Performance stats table.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract daily return series
    top_q_returns = result[STRATEGY_NAME].prices.pct_change().dropna()
    bench_returns = result[BENCHMARK_NAME].prices.pct_change().dropna()

    # Align on shared dates
    shared_dates = top_q_returns.index.intersection(bench_returns.index)
    top_q_returns = top_q_returns.loc[shared_dates]
    bench_returns = bench_returns.loc[shared_dates]

    # Fetch SPY returns aligned to the same period (used as quantstats benchmark)
    spy_returns = _fetch_spy_returns(
        start_date=top_q_returns.index.min(),
        end_date=top_q_returns.index.max(),
    )
    spy_returns = spy_returns.reindex(top_q_returns.index).dropna()

    # Save daily returns CSV (includes EqWeight and SPY for reference)
    returns_df = pd.DataFrame({
        STRATEGY_NAME: top_q_returns,
        BENCHMARK_NAME: bench_returns,
        SPY_BENCHMARK_NAME: spy_returns,
    })
    returns_path = output_dir / "backtest_returns.csv"
    returns_df.to_csv(returns_path)
    logger.info("Saved daily returns: %s", returns_path)

    # --- quantstats HTML tearsheet (benchmark = SPY) ---
    tearsheet_path = output_dir / "tearsheet.html"
    logger.info("Generating quantstats tearsheet -> %s", tearsheet_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs.reports.html(
            returns=top_q_returns,
            benchmark=spy_returns,
            title=f"{STRATEGY_NAME} vs {SPY_BENCHMARK_NAME}",
            output=str(tearsheet_path),
            download_filename=str(tearsheet_path),
        )
    logger.info("Tearsheet saved: %s", tearsheet_path)

    # --- Summary stats table (strategy vs SPY) ---
    stats = _build_stats_table(top_q_returns, spy_returns)
    stats_path = output_dir / "backtest_stats.csv"
    stats.to_csv(stats_path)
    logger.info("Stats saved: %s", stats_path)

    _print_stats(stats)
    return stats


def generate_report_top_n(
    result,
    output_dir: Path,
    n: int = TOP_N_HOLDINGS,
) -> pd.DataFrame:
    """
    Save quantstats HTML tearsheet and performance stats CSV for the top-N backtest.

    Output files:
        tearsheet_t50.html
        backtest_t50_returns.csv
        backtest_t50_stats.csv

    Parameters
    ----------
    result : bt.Result
        Output of run_backtest_top_n().
    output_dir : Path
        Directory to write output files.
    n : int
        Size of the top-N portfolio (used in titles/filenames). Default 50.

    Returns
    -------
    pd.DataFrame
        Performance stats table.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    top_n_returns = result[TOP20_STRATEGY_NAME].prices.pct_change().dropna()
    bench_returns = result[BENCHMARK_NAME].prices.pct_change().dropna()

    shared_dates = top_n_returns.index.intersection(bench_returns.index)
    top_n_returns = top_n_returns.loc[shared_dates]
    bench_returns = bench_returns.loc[shared_dates]

    spy_returns = _fetch_spy_returns(
        start_date=top_n_returns.index.min(),
        end_date=top_n_returns.index.max(),
    )
    spy_returns = spy_returns.reindex(top_n_returns.index).dropna()

    returns_df = pd.DataFrame({
        TOP20_STRATEGY_NAME: top_n_returns,
        BENCHMARK_NAME: bench_returns,
        SPY_BENCHMARK_NAME: spy_returns,
    })
    returns_path = output_dir / "backtest_t50_returns.csv"
    returns_df.to_csv(returns_path)
    logger.info("Saved top-%d daily returns: %s", n, returns_path)

    tearsheet_path = output_dir / "tearsheet_t50.html"
    logger.info("Generating quantstats tearsheet (top-%d) -> %s", n, tearsheet_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs.reports.html(
            returns=top_n_returns,
            benchmark=spy_returns,
            title=f"Top{n} vs {SPY_BENCHMARK_NAME}",
            output=str(tearsheet_path),
            download_filename=str(tearsheet_path),
        )
    logger.info("Top-%d tearsheet saved: %s", n, tearsheet_path)

    stats = _build_stats_table(top_n_returns, spy_returns, strategy_name=TOP20_STRATEGY_NAME)
    stats_path = output_dir / "backtest_t50_stats.csv"
    stats.to_csv(stats_path)
    logger.info("Top-%d stats saved: %s", n, stats_path)

    _print_stats(stats)
    return stats


def _build_stats_table(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    strategy_name: str = STRATEGY_NAME,
) -> pd.DataFrame:
    """Build a readable summary stats DataFrame."""
    def _stats(returns: pd.Series, name: str) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {
                "strategy": name,
                "cagr": qs.stats.cagr(returns),
                "sharpe": qs.stats.sharpe(returns),
                "sortino": qs.stats.sortino(returns),
                "max_drawdown": qs.stats.max_drawdown(returns),
                "calmar": qs.stats.calmar(returns),
                "volatility_ann": qs.stats.volatility(returns),
                "win_rate": qs.stats.win_rate(returns),
                "avg_return": returns.mean() * 252,
                "best_day": returns.max(),
                "worst_day": returns.min(),
                "start_date": returns.index.min().date(),
                "end_date": returns.index.max().date(),
                "n_days": len(returns),
            }

    rows = [
        _stats(strategy_returns, strategy_name),
        _stats(benchmark_returns, SPY_BENCHMARK_NAME),
    ]
    stats = pd.DataFrame(rows).set_index("strategy")

    # Active stats (strategy vs benchmark)
    active_return = qs.stats.cagr(strategy_returns) - qs.stats.cagr(benchmark_returns)
    stats.loc["Active", "cagr"] = active_return

    return stats


def _print_stats(stats: pd.DataFrame) -> None:
    print(f"\n{'='*55}")
    print("Backtest Performance Summary")
    print(f"{'='*55}")
    fmt_cols = ["cagr", "sharpe", "sortino", "max_drawdown", "volatility_ann"]
    display = stats[fmt_cols].copy()
    display.columns = ["CAGR", "Sharpe", "Sortino", "Max DD", "Vol (ann)"]
    for col in ["CAGR", "Max DD", "Vol (ann)"]:
        display[col] = display[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
    for col in ["Sharpe", "Sortino"]:
        display[col] = display[col].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    print(display.to_string())
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.fundamental_loader import get_fundamentals
    from data.price_loader import get_prices
    from data.universe import load_universe
    from factors.composite import assign_quintiles, compute_composite
    from factors.momentum import rank_momentum
    from factors.quality import rank_quality

    output_dir = Path("output")

    # Load universe and data
    universe_df = load_universe("russell1000.csv")
    tickers = universe_df["ticker"].head(50).tolist()   # Smoke test with 50 tickers
    ticker_sectors = dict(zip(universe_df["ticker"], universe_df["sector"]))

    prices = get_prices(tickers, start="2018-01-01", cache_dir="cache/prices")
    fund_df = get_fundamentals(
        tickers,
        source="simfin",
        cache_dir="cache/fundamentals",
        ticker_sectors=ticker_sectors,
    )

    # Compute factor signals
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)

    # Run backtest
    result = run_backtest(prices, composite, quintiles)

    # Print bt summary
    print("\nbt Performance Summary:")
    result.display()

    # Generate quantstats report
    stats = generate_report(result, output_dir)
    print(f"\nTearsheet written to: {output_dir / 'tearsheet.html'}")

    # Top-50 concentrated backtest
    result_t50 = run_backtest_top_n(prices, composite)
    print("\nTop-50 bt Performance Summary:")
    result_t50.display()
    stats_t50 = generate_report_top_n(result_t50, output_dir)
    print(f"\nTop-50 tearsheet: {output_dir / 'tearsheet_t50.html'}")
