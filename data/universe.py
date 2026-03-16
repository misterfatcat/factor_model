"""
universe.py
-----------
Load and filter the Russell 1000 constituent list from the iShares ETF CSV.

Usage:
    from data.universe import load_universe
    df = load_universe("russell1000.csv")
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_universe(
    csv_path: str | Path,
    min_etf_holding_m: float = 0.0,
) -> pd.DataFrame:
    """
    Parse the iShares Russell 1000 ETF holdings CSV and return a clean
    DataFrame of equity constituents.

    Parameters
    ----------
    csv_path : str | Path
        Path to the iShares holdings CSV (e.g. 'russell1000.csv').
    min_etf_holding_m : float
        Minimum ETF holding value in millions USD. Default 0 (keep all).
        NOTE: this is the fund's dollar holding in a stock, NOT the stock's
        total market cap. All Russell 1000 members are large-cap, so the
        default keeps the full ~1000 name universe. Set to e.g. 1.0 to
        drop any data-error rows with near-zero holding values.

    Returns
    -------
    pd.DataFrame with columns:
        ticker           - exchange ticker symbol
        company_name     - full company name
        sector           - GICS sector
        market_value_usd - market value in USD (from ETF weight x AUM proxy)

    Notes
    -----
    - Survivorship bias: this is a point-in-time snapshot as of the CSV date.
      The backtest will be affected by survivorship bias until we add a
      historical constituent database. Acknowledged and deferred.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Universe CSV not found: {csv_path}")

    # iShares CSV has 9 rows of fund metadata before the actual header row
    raw = pd.read_csv(csv_path, skiprows=9, thousands=",")

    # Normalize column names: lowercase, replace spaces/special chars with _
    raw.columns = (
        raw.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s\(\)%/]+", "_", regex=True)
        .str.strip("_")
    )

    # Keep only equity rows -- this also drops the footer disclaimer text
    if "asset_class" not in raw.columns:
        raise ValueError(
            f"Expected 'Asset Class' column not found. Columns present: {raw.columns.tolist()}"
        )

    equity = raw[raw["asset_class"].str.strip().str.lower() == "equity"].copy()

    if equity.empty:
        raise ValueError("No equity rows found after filtering. Check CSV format.")

    # Parse market value: strip any remaining commas (thousands= handles most)
    equity["market_value_usd"] = pd.to_numeric(
        equity["market_value"].astype(str).str.replace(",", ""), errors="coerce"
    )

    # Apply ETF holding filter (catches zero/negative data errors)
    min_holding = min_etf_holding_m * 1_000_000
    before = len(equity)
    equity = equity[equity["market_value_usd"] >= min_holding]
    dropped = before - len(equity)
    if dropped > 0:
        logger.warning(
            "Dropped %d tickers below %.1fM ETF holding threshold.", dropped, min_etf_holding_m
        )

    # Select and rename final columns
    result = equity[["ticker", "name", "sector", "exchange", "market_value_usd"]].copy()
    result = result.rename(columns={"name": "company_name"})

    # Clean ticker: strip whitespace and quotes (iShares sometimes wraps in "")
    result["ticker"] = result["ticker"].str.strip().str.strip('"')

    # iShares CSV uses non-standard ticker formats for some names.
    # Map to Yahoo Finance format so yfinance fetches work correctly.
    _ISHARES_TO_YAHOO = {
        "BRKB": "BRK-B",
        "BRKA": "BRK-A",
        "BFB":  "BF-B",
        "BFA":  "BF-A",
    }
    result["ticker"] = result["ticker"].replace(_ISHARES_TO_YAHOO)
    fixed = result["ticker"].isin(_ISHARES_TO_YAHOO.values()).sum()
    if fixed:
        logger.info("Remapped %d iShares tickers to Yahoo Finance format.", fixed)

    result = result.reset_index(drop=True)

    logger.info(
        "Universe loaded: %d tickers across %d sectors (CSV: %s)",
        len(result),
        result["sector"].nunique(),
        csv_path.name,
    )

    _print_summary(result)
    return result


def _print_summary(df: pd.DataFrame) -> None:
    """Print a quick data quality summary to stdout."""
    print(f"\n{'='*50}")
    print("Universe Summary")
    print(f"{'='*50}")
    print(f"  Total tickers : {len(df)}")
    print(f"  Sectors       : {df['sector'].nunique()}")
    print(f"  Market cap    : ${df['market_value_usd'].sum() / 1e9:.1f}B total")
    print("\n  Sector breakdown:")
    sector_counts = df.groupby("sector").size().sort_values(ascending=False)
    for sector, count in sector_counts.items():
        print(f"    {sector:<40} {count:>4}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Default: look for CSV in project root relative to this file
    project_root = Path(__file__).parent.parent
    universe_df = load_universe(project_root / "russell1000.csv")
    print(universe_df.head(10).to_string())
