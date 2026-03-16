"""
run_all.py
----------
Phase 2 master pipeline.

1. Find latest screener Excel in output/
2. Run 5 macro signals + aggregate
3. Run sector rotation
4. Run 4 filters on Top 100 with tqdm
5. Write output/phase2_ranked_YYYYMMDD.xlsx

Usage:
    python pipeline/run_all.py
    python pipeline/run_all.py --refresh
    python pipeline/run_all.py --dry-run
    python pipeline/run_all.py --top-n 50
"""
import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from macro.yield_curve import compute_yield_curve_signal
from macro.volatility import compute_volatility_signal
from macro.credit_spreads import compute_credit_spreads_signal
from macro.dollar import compute_dollar_signal
from macro.commodities import compute_commodities_signal
from macro.aggregate import compute_macro_regime
from sector.sector_rotation import compute_sector_rotation, get_sector_label
from filters.ptj_filter import run_ptj_filter
from filters.griffin_filter import run_griffin_filter
from filters.marks_filter import run_marks_filter
from filters.piotroski_filter import run_piotroski_filter

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"

HEADER_FILL = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)

STALE_DAYS = 7


def _find_latest_screener(output_dir: Path) -> Path:
    """Return the most recently dated russell1000_screen_*.xlsx file."""
    files = sorted(output_dir.glob("russell1000_screen_*.xlsx"))
    if not files:
        raise FileNotFoundError(
            f"No screener Excel found in {output_dir}. Run screener/monthly_screen.py first."
        )
    return files[-1]


def _verdict_emoji(result: dict) -> str:
    return "✅" if result.get("verdict") == "BUY" else "❌"


def run_all(
    force_refresh: bool = False,
    dry_run: bool = False,
    top_n: int = 100,
) -> pd.DataFrame:
    # 1. Find screener file
    screener_path = _find_latest_screener(OUTPUT_DIR)
    file_age = datetime.today() - datetime.fromtimestamp(screener_path.stat().st_mtime)
    if file_age > timedelta(days=STALE_DAYS):
        logger.warning(
            "Screener file is %d days old: %s. Consider re-running monthly_screen.py.",
            file_age.days, screener_path.name,
        )
    logger.info("Using screener: %s", screener_path.name)

    # 2. Macro signals
    logger.info("Running macro signals...")
    compute_yield_curve_signal()
    compute_volatility_signal()
    compute_credit_spreads_signal()
    compute_dollar_signal()
    compute_commodities_signal()
    regime = compute_macro_regime()
    logger.info("Macro regime: %s (conviction=%d)", regime["regime"], regime["conviction"])

    # 3. Sector rotation
    logger.info("Running sector rotation...")
    rotation = compute_sector_rotation()

    # 4. Load Top N from screener
    top_df = pd.read_excel(screener_path, sheet_name="Top 100", engine="openpyxl")
    col_map = {c: c.strip() for c in top_df.columns}
    top_df.rename(columns=col_map, inplace=True)

    ticker_col = next((c for c in top_df.columns if c.lower() == "ticker"), None)
    sector_col = next((c for c in top_df.columns if "sector" in c.lower()), None)
    score_col  = next((c for c in top_df.columns
                       if "composite score" in c.lower() or c == "composite_score"), None)
    name_col   = next((c for c in top_df.columns if "company" in c.lower()), None)

    if ticker_col is None:
        raise ValueError("No 'Ticker' column found in screener output.")

    top_df = top_df.head(top_n)

    # 5. Run filters — append verdicts to top_df in screener order
    logger.info("Running filters on %d tickers...", len(top_df))
    ptj_col, griffin_col, marks_col, piotroski_col = [], [], [], []

    for _, stock in tqdm(top_df.iterrows(), total=len(top_df), desc="Filters"):
        ticker = str(stock[ticker_col]).strip()
        sector = str(stock[sector_col]).strip() if sector_col else ""

        ptj_col.append(_verdict_emoji(run_ptj_filter(ticker, force_refresh=force_refresh)))
        griffin_col.append(_verdict_emoji(run_griffin_filter(ticker, sector, force_refresh=force_refresh)))
        marks_col.append(_verdict_emoji(run_marks_filter(ticker)))
        piotroski_col.append(_verdict_emoji(run_piotroski_filter(ticker)))

    result_df = top_df.copy().reset_index(drop=True)
    result_df["PTJ"]       = ptj_col
    result_df["Griffin"]   = griffin_col
    result_df["Marks"]     = marks_col
    result_df["Piotroski"] = piotroski_col

    _print_summary(regime, rotation, result_df)

    if dry_run:
        logger.info("Dry run — skipping Excel write.")
        return result_df

    # Write Top 20 and Macro & Sector into the existing screener Excel
    screener_path = _find_latest_screener(OUTPUT_DIR)
    _append_phase2_sheets(result_df, regime, rotation, screener_path)
    print(f"\nOutput: {screener_path}")
    return result_df


def _print_summary(regime: dict, rotation: list, result_df: pd.DataFrame) -> None:
    print(f"\n{'='*55}")
    print(f"  Phase 2 Run Summary")
    print(f"{'='*55}")
    print(f"  Macro regime  : {regime['regime']} (conviction: {regime['conviction']})")
    top3 = [r["sector"] for r in rotation[:3]]
    print(f"  Top 3 sectors : {', '.join(top3)}")
    for col in ["PTJ", "Griffin", "Marks", "Piotroski"]:
        if col in result_df.columns:
            passes = (result_df[col] == "✅").sum()
            print(f"  {col:<12}: {passes} / {len(result_df)} pass")
    print(f"{'='*55}\n")


def _append_phase2_sheets(
    result_df: pd.DataFrame,
    regime: dict,
    rotation: list,
    screener_path: Path,
) -> None:
    """Add 'Top 100 Signals' and 'Macro & Sector' sheets to the existing screener Excel."""

    # Build macro rows
    macro_rows = [
        {"Item": "Macro Regime", "Value": regime["regime"]},
        {"Item": "Conviction",   "Value": regime["conviction"]},
        {"Item": "Summary",      "Value": regime["summary"]},
        {"Item": "",             "Value": ""},
        {"Item": "--- Sector Rotation ---", "Value": ""},
    ]
    for r in rotation:
        macro_rows.append({
            "Item":  f"{r['rank']}. {r['sector']} ({r['etf']})",
            "Value": f"{r['label']}  score={r['score']:+.4f}",
        })
    macro_rows.append({"Item": "", "Value": ""})
    macro_rows.append({
        "Item":  "NOTE",
        "Value": "In RISK_OFF regime, discount all BUY signals by one tier",
    })
    macro_df = pd.DataFrame(macro_rows)

    # Open existing workbook and add/replace sheets
    wb = load_workbook(screener_path)
    for sheet_name in ["Top 100 Signals", "Top 20", "Macro & Sector"]:
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]

    # Write data into new sheets via openpyxl directly
    def _df_to_ws(wb, df, sheet_name):
        ws = wb.create_sheet(sheet_name)
        ws.append(list(df.columns))
        for row in df.itertuples(index=False):
            ws.append(list(row))
        return ws

    ws_signals = _df_to_ws(wb, result_df, "Top 100 Signals")
    ws_macro   = _df_to_ws(wb, macro_df, "Macro & Sector")

    _format_rankings_sheet(ws_signals, result_df)
    _format_macro_sheet(ws_macro)

    wb.save(screener_path)
    logger.info("Phase 2 sheets added to: %s", screener_path)


ALT_ROW_FILL = PatternFill(start_color="EEF2FF", end_color="EEF2FF", fill_type="solid")


def _format_rankings_sheet(ws, result_df: pd.DataFrame) -> None:
    n_rows = ws.max_row
    n_cols = ws.max_column

    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

    col_widths = {
        "Composite Rank": 14, "Ticker": 10, "Company Name": 32, "Sector": 26,
        "Composite Score": 15, "Momentum Score": 14, "Quality Score": 14,
        "PTJ": 6, "Griffin": 8, "Marks": 7, "Piotroski": 10,
    }
    headers = [ws.cell(1, c).value for c in range(1, n_cols + 1)]
    for col_idx, header in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(header, 12)

    # Alternating row fill
    for row_idx in range(2, n_rows + 1):
        if row_idx % 2 == 0:
            for col_idx in range(1, n_cols + 1):
                cell = ws.cell(row_idx, col_idx)
                if cell.fill.fill_type == "none" or cell.fill.start_color.rgb == "00000000":
                    cell.fill = ALT_ROW_FILL

    # Centre-align filter verdict columns
    for col_name in ["PTJ", "Griffin", "Marks", "Piotroski"]:
        if col_name in headers:
            col_idx = headers.index(col_name) + 1
            for row_idx in range(2, n_rows + 1):
                ws.cell(row_idx, col_idx).alignment = Alignment(horizontal="center")


def _format_macro_sheet(ws) -> None:
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 60


def _parse_args():
    p = argparse.ArgumentParser(description="Phase 2: macro + sector + filters pipeline")
    p.add_argument("--refresh",  action="store_true", help="Force re-fetch all data")
    p.add_argument("--dry-run",  action="store_true", help="Skip Excel write")
    p.add_argument("--top-n",    type=int, default=100, help="Number of stocks to filter")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()
    run_all(force_refresh=args.refresh, dry_run=args.dry_run, top_n=args.top_n)
