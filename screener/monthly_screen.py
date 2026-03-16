"""
monthly_screen.py
-----------------
Standalone monthly screener. Reads cached price and fundamental data,
recomputes composite factor scores for the full Russell 1000 universe,
and writes a ranked Excel workbook.

Run this script at the start of each month after markets close on the
last trading day of the prior month. Cached data is used if fresh;
stale data is automatically re-fetched.

Excel output (output/russell1000_screen_YYYYMMDD.xlsx):
  Sheet "All Stocks"  - All ~1000 stocks, sorted by Composite Score desc
  Sheet "Top 100"     - Top 100 by Composite Score

Columns:
  Composite Rank, Ticker, Company Name, Sector, Exchange,
  Composite Score, Momentum Score, Quality Score,
  Momentum Rank, Quality Rank,
  Trailing 12M Return, Market Cap ($M),
  Quintile

Usage:
    python screener/monthly_screen.py
    python screener/monthly_screen.py --tickers AAPL MSFT NVDA   # subset
    python screener/monthly_screen.py --refresh                   # force re-fetch
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.earnings_loader import get_earnings_dates
from data.fundamental_loader import get_fundamentals
from data.price_loader import get_prices
from data.universe import load_universe
from factors.composite import assign_quintiles, compute_composite, latest_summary
from factors.momentum import compute_momentum, rank_momentum
from factors.quality import rank_quality

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
UNIVERSE_CSV = PROJECT_ROOT / "russell1000.csv"
PRICE_START = "2013-01-01"    # Need 12+ months before first signal + history for backtest


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_screener(
    tickers: list[str] | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Full screener pipeline: load data → compute scores → return summary DataFrame.

    Parameters
    ----------
    tickers : list[str] | None
        Subset of tickers to screen. None = full Russell 1000 universe.
    force_refresh : bool
        Re-fetch all data even if cache is fresh.

    Returns
    -------
    pd.DataFrame sorted by composite_score descending.
    """
    # --- Universe ---
    universe_df = load_universe(UNIVERSE_CSV)
    if tickers:
        universe_df = universe_df[universe_df["ticker"].isin(tickers)].copy()
        logger.info("Screening %d specified tickers.", len(universe_df))

    ticker_list = universe_df["ticker"].tolist()

    # --- Prices ---
    logger.info("Loading prices (%d tickers)...", len(ticker_list))
    prices = get_prices(
        tickers=ticker_list,
        start=PRICE_START,
        cache_dir=CACHE_DIR / "prices",
        force_refresh=force_refresh,
    )

    # --- Fundamentals (yfinance = current, no delay) ---
    logger.info("Loading fundamentals (yfinance)...")
    ticker_sectors = dict(zip(universe_df["ticker"], universe_df["sector"]))
    fund_df = get_fundamentals(
        tickers=ticker_list,
        source="yfinance",
        cache_dir=CACHE_DIR / "fundamentals",
        force_refresh=force_refresh,
        ticker_sectors=ticker_sectors,
    )

    # --- Factor signals ---
    logger.info("Computing factor signals...")
    mom_signal = compute_momentum(prices)
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)

    # --- Latest cross-section ---
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)

    # --- Add trailing 12M return ---
    summary = _add_trailing_returns(summary, prices)

    # --- Add 52-week drawdown ---
    summary = _add_drawdown_52w(summary, prices)

    # --- Add momentum direction (accelerating / stable / decelerating) ---
    summary = _add_momentum_direction(summary, mom_rank)

    # --- Earnings dates ---
    logger.info("Fetching upcoming earnings dates...")
    earnings_df = get_earnings_dates(ticker_list, CACHE_DIR / "earnings", force_refresh)
    summary = summary.merge(earnings_df, on="ticker", how="left")

    # --- Clean up for display ---
    summary = _format_for_output(summary, universe_df, fund_df)

    return summary


def _add_trailing_returns(summary: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add trailing 12-month total return (price only, not total return)."""
    DAYS_12M = 252
    if len(prices) < DAYS_12M + 1:
        summary["trailing_12m_return"] = float("nan")
        return summary

    latest_prices = prices.iloc[-1]
    prior_prices = prices.iloc[-(DAYS_12M + 1)]
    trailing_ret = (latest_prices / prior_prices - 1.0)   # Series indexed by ticker

    summary["trailing_12m_return"] = summary["ticker"].map(trailing_ret)
    return summary


def _add_drawdown_52w(summary: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """
    Add drawdown_52w: (current_price - 52w_rolling_high) / 52w_rolling_high.
    Values are ≤ 0 (e.g. -0.15 means 15% below the 52-week high).
    """
    DAYS_52W = 252
    if len(prices) < 2:
        summary["drawdown_52w"] = float("nan")
        return summary

    current_price = prices.iloc[-1]
    # Rolling max over up to 252 days; min_periods=1 so recent IPOs still get a value
    high_52w = prices.tail(DAYS_52W).max()
    drawdown = (current_price - high_52w) / high_52w

    summary["drawdown_52w"] = summary["ticker"].map(drawdown).round(4)
    return summary


def _add_momentum_direction(
    summary: pd.DataFrame,
    mom_rank: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add momentum_direction: compare the current month's 12-1 momentum score
    to the score from ~21 trading days ago (one calendar month).

    Labels:
      "Accelerating"  — change > +0.05 (score rose more than 5 ppts)
      "Stable"        — change within ±0.05
      "Decelerating"  — change < -0.05
    """
    THRESHOLD = 0.05
    PRIOR_DAYS = 21  # ~1 calendar month of trading days

    if mom_rank.empty or len(mom_rank) < 2:
        summary["momentum_direction"] = ""
        return summary

    latest_idx = len(mom_rank) - 1
    prior_idx = max(0, latest_idx - PRIOR_DAYS)

    current_mom = mom_rank.iloc[latest_idx]
    prior_mom = mom_rank.iloc[prior_idx]
    change = current_mom - prior_mom

    def _label(delta: float) -> str:
        if pd.isna(delta):
            return ""
        if delta > THRESHOLD:
            return "Accelerating"
        if delta < -THRESHOLD:
            return "Decelerating"
        return "Stable"

    direction = change.map(_label)
    summary["momentum_direction"] = summary["ticker"].map(direction)
    return summary


def _format_for_output(
    summary: pd.DataFrame,
    universe_df: pd.DataFrame,
    fund_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rename, reorder, and format columns for the Excel output."""
    # Market cap from universe (ETF holding value as proxy; ordered correctly)
    market_cap = universe_df.set_index("ticker")["market_value_usd"] / 1e6
    summary["market_cap_m"] = summary["ticker"].map(market_cap)

    # Round score columns
    for col in ["momentum_score", "quality_score", "composite_score"]:
        if col in summary.columns:
            summary[col] = summary[col].round(4)

    for col in ["trailing_12m_return"]:
        if col in summary.columns:
            summary[col] = summary[col].round(4)

    summary["market_cap_m"] = summary["market_cap_m"].round(1)

    # Add composite rank as first column (1 = best)
    summary["composite_rank_display"] = (
        summary["composite_score"]
        .rank(ascending=False, na_option="bottom", method="min")
    )

    # Earnings soon flag: earnings within the next 30 days
    today = pd.Timestamp.today().normalize()
    if "next_earnings_date" in summary.columns:
        summary["earnings_soon"] = (
            (summary["next_earnings_date"] - today).dt.days.between(0, 29)
        )
    else:
        summary["earnings_soon"] = False

    # Quality proxy column — shows which metric was used per ticker
    proxy_map: dict[str, str] = {}
    if fund_df is not None and "quality_proxy_used" in fund_df.columns:
        proxy_map = fund_df.groupby("ticker")["quality_proxy_used"].last().to_dict()
    ticker_sectors = dict(zip(universe_df["ticker"], universe_df["sector"]))

    def _infer_proxy_label(ticker: str) -> str:
        if ticker in proxy_map:
            return proxy_map[ticker]
        # Ticker was excluded from fund_df — infer expected label from sector
        sector = ticker_sectors.get(ticker, "")
        if sector in ("Financials", "Real Estate"):
            return "EXCLUDED"
        return "EXCLUDED"

    summary["quality_proxy"] = summary["ticker"].map(_infer_proxy_label)

    # Final column order matching spec
    col_order = [
        "composite_rank_display",
        "ticker",
        "company_name",
        "sector",
        "exchange",
        "composite_score",
        "momentum_score",
        "momentum_direction",
        "quality_score",
        "quality_proxy",
        "composite_rank",
        "momentum_rank",
        "quality_rank",
        "quintile",
        "trailing_12m_return",
        "drawdown_52w",
        "market_cap_m",
        "next_earnings_date",
        "earnings_confirmed",
        "earnings_soon",
    ]
    col_order = [c for c in col_order if c in summary.columns]
    summary = summary[col_order].sort_values("composite_score", ascending=False).reset_index(drop=True)

    return summary


# ---------------------------------------------------------------------------
# Excel writer
# ---------------------------------------------------------------------------

HEADER_LABELS = {
    "composite_rank_display": "Composite Rank",
    "ticker": "Ticker",
    "company_name": "Company Name",
    "sector": "Sector",
    "exchange": "Exchange",
    "composite_score": "Composite Score",
    "momentum_score": "Momentum Score",
    "momentum_direction": "Momentum Direction",
    "quality_score": "Quality Score",
    "quality_proxy": "Quality Proxy",
    "composite_rank": "Composite Rank (int)",
    "momentum_rank": "Momentum Rank",
    "quality_rank": "Quality Rank",
    "quintile": "Quintile",
    "trailing_12m_return": "Trailing 12M Return",
    "drawdown_52w": "52W Drawdown",
    "market_cap_m": "Market Cap ($M, ETF proxy)",
    "next_earnings_date": "Next Earnings Date",
    "earnings_confirmed": "Confirmed",
    "earnings_soon": "Earnings Soon",
}

EARNINGS_COLS = ["next_earnings_date", "earnings_confirmed", "earnings_soon"]

SCORE_COLUMNS = ["composite_score", "momentum_score", "quality_score"]
RETURN_COLUMNS = ["trailing_12m_return"]
HEADER_FILL = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
ALT_ROW_FILL = PatternFill(start_color="EEF2FF", end_color="EEF2FF", fill_type="solid")


def write_excel(
    summary: pd.DataFrame,
    output_path: Path,
    top_n: int = 100,
) -> None:
    """
    Write the screener results to a formatted Excel workbook.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of run_screener(). Sorted by composite_score descending.
    output_path : Path
        Full path to the .xlsx file to create.
    top_n : int
        Number of rows in the "Top N" sheet. Default 100.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_date = datetime.today().strftime("%Y-%m-%d")

    # Rename columns for display
    display_df = summary.rename(columns=HEADER_LABELS)
    display_df.index = range(1, len(display_df) + 1)  # 1-based row index for Excel

    top_df = display_df.head(top_n)

    # Strip earnings columns from All Stocks sheet
    earnings_display_cols = [HEADER_LABELS.get(c, c) for c in EARNINGS_COLS]
    all_stocks_df = display_df.drop(
        columns=[c for c in earnings_display_cols if c in display_df.columns]
    )

    with pd.ExcelWriter(str(output_path), engine="openpyxl") as writer:
        all_stocks_df.to_excel(writer, sheet_name="All Stocks", index=False)
        top_df.to_excel(writer, sheet_name=f"Top {top_n}", index=False)

    # Post-process with openpyxl for formatting
    wb = load_workbook(output_path)

    for sheet_name in [f"Top {top_n}", "All Stocks"]:
        ws = wb[sheet_name]
        is_top_sheet = sheet_name == f"Top {top_n}"
        _format_sheet(ws, summary, is_top_sheet=is_top_sheet)

    wb.save(output_path)
    logger.info("Excel written: %s", output_path)


EARNINGS_SOON_FILL = PatternFill(start_color="FFA500", end_color="FFA500", fill_type="solid")


def _format_sheet(ws, summary: pd.DataFrame, is_top_sheet: bool = False) -> None:
    """Apply formatting to one worksheet."""
    n_rows = ws.max_row
    n_cols = ws.max_column

    # --- Header row ---
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.row_dimensions[1].height = 30

    # --- Freeze header ---
    ws.freeze_panes = "A2"

    # --- Alternate row fill ---
    for row_idx in range(2, n_rows + 1):
        if row_idx % 2 == 0:
            for cell in ws[row_idx]:
                if cell.fill.fill_type == "none" or cell.fill.start_color.rgb == "00000000":
                    cell.fill = ALT_ROW_FILL

    # --- Column widths ---
    col_widths = {
        "Composite Rank": 12,
        "Ticker": 10,
        "Company Name": 32,
        "Sector": 28,
        "Exchange": 10,
        "Composite Score": 14,
        "Momentum Score": 14,
        "Momentum Direction": 18,
        "Quality Score": 14,
        "Quality Proxy": 16,
        "Composite Rank (int)": 14,
        "Momentum Rank": 14,
        "Quality Rank": 14,
        "Quintile": 10,
        "Trailing 12M Return": 16,
        "52W Drawdown": 14,
        "Market Cap ($M, ETF proxy)": 20,
        "Next Earnings Date": 16,
        "Confirmed": 10,
        "Earnings Soon": 12,
    }
    for col_idx, col in enumerate(ws.iter_cols(min_row=1, max_row=1), start=1):
        header_val = col[0].value
        width = col_widths.get(header_val, 14)
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # --- Color scale on score columns ---
    score_col_names = [HEADER_LABELS.get(c, c) for c in SCORE_COLUMNS]
    ret_col_names = [HEADER_LABELS.get(c, c) for c in RETURN_COLUMNS]

    headers = [ws.cell(1, c).value for c in range(1, n_cols + 1)]

    for col_name in score_col_names + ret_col_names:
        if col_name not in headers:
            continue
        col_idx = headers.index(col_name) + 1
        col_letter = get_column_letter(col_idx)
        data_range = f"{col_letter}2:{col_letter}{n_rows}"
        # Green = high, white = mid, red = low
        rule = ColorScaleRule(
            start_type="min",   start_color="F8696B",   # Red
            mid_type="num",     mid_value=0.5,           mid_color="FFFFFF",
            end_type="max",     end_color="63BE7B",     # Green
        )
        ws.conditional_formatting.add(data_range, rule)

    # --- Format trailing return as percentage ---
    if "Trailing 12M Return" in headers:
        col_idx = headers.index("Trailing 12M Return") + 1
        col_letter = get_column_letter(col_idx)
        for row_idx in range(2, n_rows + 1):
            ws[f"{col_letter}{row_idx}"].number_format = "0.00%"

    # --- Format 52W Drawdown as percentage ---
    if "52W Drawdown" in headers:
        col_idx = headers.index("52W Drawdown") + 1
        col_letter = get_column_letter(col_idx)
        for row_idx in range(2, n_rows + 1):
            ws[f"{col_letter}{row_idx}"].number_format = "0.00%"

    # --- Color-code Momentum Direction cells ---
    _DIRECTION_FILLS = {
        "Accelerating": PatternFill(start_color="63BE7B", end_color="63BE7B", fill_type="solid"),  # green
        "Stable":       PatternFill(start_color="FFEB84", end_color="FFEB84", fill_type="solid"),  # yellow
        "Decelerating": PatternFill(start_color="F8696B", end_color="F8696B", fill_type="solid"),  # red
    }
    if "Momentum Direction" in headers:
        col_idx = headers.index("Momentum Direction") + 1
        col_letter = get_column_letter(col_idx)
        for row_idx in range(2, n_rows + 1):
            cell = ws[f"{col_letter}{row_idx}"]
            direction_fill = _DIRECTION_FILLS.get(cell.value)
            if direction_fill:
                cell.fill = direction_fill

    # --- Center-align rank and quintile columns ---
    center_cols = ["Composite Rank", "Momentum Rank", "Quality Rank", "Quintile",
                   "Composite Rank (int)", "Exchange"]
    for col_name in center_cols:
        if col_name not in headers:
            continue
        col_idx = headers.index(col_name) + 1
        col_letter = get_column_letter(col_idx)
        for row_idx in range(2, n_rows + 1):
            ws[f"{col_letter}{row_idx}"].alignment = Alignment(horizontal="center")

    # --- Earnings date formatting (Top sheet only) ---
    if is_top_sheet:
        date_col_name = HEADER_LABELS.get("next_earnings_date", "Next Earnings Date")
        soon_col_name = HEADER_LABELS.get("earnings_soon", "Earnings Soon")

        if date_col_name in headers:
            date_col_idx = headers.index(date_col_name) + 1
            date_col_letter = get_column_letter(date_col_idx)
            for row_idx in range(2, n_rows + 1):
                ws[f"{date_col_letter}{row_idx}"].number_format = "YYYY-MM-DD"

        if date_col_name in headers and soon_col_name in headers:
            date_col_idx = headers.index(date_col_name) + 1
            soon_col_idx = headers.index(soon_col_name) + 1
            for row_idx in range(2, n_rows + 1):
                soon_cell = ws.cell(row_idx, soon_col_idx)
                if soon_cell.value:
                    date_cell = ws.cell(row_idx, date_col_idx)
                    date_cell.fill = EARNINGS_SOON_FILL


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Russell 1000 factor model monthly screener"
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Screen only these tickers (default: full universe)",
    )
    parser.add_argument(
        "--refresh", action="store_true", default=False,
        help="Force re-fetch of prices and fundamentals (ignore cache)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output Excel path (default: output/russell1000_screen_YYYYMMDD.xlsx)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = _parse_args()

    run_date = datetime.today().strftime("%Y%m%d")
    output_path = Path(args.output) if args.output else (
        OUTPUT_DIR / f"russell1000_screen_{run_date}.xlsx"
    )

    print(f"\nRussell 1000 Factor Model Screener")
    print(f"Run date : {datetime.today().strftime('%Y-%m-%d')}")
    print(f"Output   : {output_path}")
    print(f"{'='*50}\n")

    summary = run_screener(
        tickers=args.tickers,
        force_refresh=args.refresh,
    )

    print(f"\nTop 20 stocks by Composite Score:")
    display_cols = ["ticker", "company_name", "sector",
                    "composite_score", "momentum_score", "quality_score",
                    "quintile", "trailing_12m_return"]
    display_cols = [c for c in display_cols if c in summary.columns]
    print(summary[display_cols].head(20).to_string(index=False))

    write_excel(summary, output_path)

    print(f"\nDone. Open {output_path} in Excel.")
