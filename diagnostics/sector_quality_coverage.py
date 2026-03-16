"""
sector_quality_coverage.py
--------------------------
Diagnostic: summarise GP/A coverage in the cached yfinance fundamentals
by GICS sector, using the Russell 1000 universe CSV as the sector map.

No network calls, no writes.

Usage:
    .venv/bin/python diagnostics/sector_quality_coverage.py
"""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CACHE_PARQUET = PROJECT_ROOT / "cache" / "fundamentals" / "fundamentals_yfinance.parquet"
UNIVERSE_CSV  = PROJECT_ROOT / "russell1000.csv"


def load_universe_simple(csv_path: Path) -> pd.DataFrame:
    """Minimal parser for the iShares-format Russell 1000 CSV."""
    df = pd.read_csv(csv_path, skiprows=9, thousands=",")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Keep equities only
    asset_col = next(c for c in df.columns if "asset" in c)
    df = df[df[asset_col].str.strip().str.lower() == "equity"].copy()
    ticker_col = next(c for c in df.columns if "ticker" in c)
    sector_col = next(c for c in df.columns if "sector" in c)
    df = df[[ticker_col, sector_col]].rename(columns={ticker_col: "ticker", sector_col: "sector"})
    # Normalise BRK-B style tickers
    df["ticker"] = df["ticker"].str.replace("BRKB", "BRK-B").str.replace("BRK B", "BRK-B")
    return df.drop_duplicates("ticker").reset_index(drop=True)


def main() -> None:
    if not CACHE_PARQUET.exists():
        print(f"Cache not found: {CACHE_PARQUET}")
        print("Run the screener once (without --refresh) to build the cache.")
        sys.exit(1)

    fund_df = pd.read_parquet(CACHE_PARQUET)
    universe_df = load_universe_simple(UNIVERSE_CSV)

    # Latest GP/A per ticker (take most recent available_date row)
    latest = (
        fund_df.sort_values("available_date")
        .drop_duplicates("ticker", keep="last")[["ticker", "gp_to_assets"]]
    )

    # Merge sector info
    merged = universe_df.merge(latest, on="ticker", how="left")

    # Coverage stats per sector
    total   = merged.groupby("sector")["ticker"].count().rename("universe")
    has_gpa = merged[merged["gp_to_assets"].notna()].groupby("sector")["ticker"].count().rename("has_gp_a")
    failed  = merged[merged["gp_to_assets"].isna()].groupby("sector")["ticker"].count().rename("failed")

    summary = pd.concat([total, has_gpa, failed], axis=1).fillna(0).astype(int)
    summary["coverage_%"] = (summary["has_gp_a"] / summary["universe"] * 100).round(1)
    summary = summary.sort_values("failed", ascending=False)

    print("\nSector GP/A Coverage (from cached yfinance fundamentals)")
    print("=" * 65)
    print(summary.to_string())

    universe_total = summary["universe"].sum()
    failed_total   = summary["failed"].sum()
    print(f"\nTotal universe : {universe_total}")
    print(f"Total failed   : {failed_total}  ({failed_total/universe_total*100:.1f}%)")

    # List specific failed tickers for the worst sector
    worst_sector = summary.index[0]
    worst_tickers = merged[
        (merged["sector"] == worst_sector) & (merged["gp_to_assets"].isna())
    ]["ticker"].tolist()
    print(f"\nFailed tickers in '{worst_sector}' ({len(worst_tickers)} total):")
    print(", ".join(sorted(worst_tickers)[:40]))

    # If quality_proxy_used column exists, show proxy breakdown
    if "quality_proxy_used" in fund_df.columns:
        proxy_latest = (
            fund_df.sort_values("available_date")
            .drop_duplicates("ticker", keep="last")[["ticker", "quality_proxy_used"]]
        )
        print("\nQuality proxy breakdown (latest per ticker):")
        print(proxy_latest["quality_proxy_used"].value_counts().to_string())


if __name__ == "__main__":
    main()
