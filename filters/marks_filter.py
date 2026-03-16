# filters/marks_filter.py
"""
marks_filter.py
---------------
Howard Marks credit + balance sheet screen.
BUY only if:
  1. HY credit spread (BAMLH0A0HYM2) < 5.50% (550 bps)
  2. Altman Z' score > 1.8

Altman Z' (non-manufacturer):
  Z' = 6.56*(WC/TA) + 3.26*(RE/TA) + 6.72*(OpInc/TA) + 1.05*(BVE/TL)
  WC=Current Assets - Current Liabilities, RE=Retained Earnings,
  OpInc=Operating Income (EBIT proxy), BVE=Stockholders Equity,
  TA=Total Assets, TL=Total Liabilities

90-day publication lag on quarterly data.
"""
import json
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent

CREDIT_SPREAD_BEARISH = 5.50
ALTMAN_Z_MIN = 1.8
LAG_DAYS = 90


def _find_row(df: pd.DataFrame, keyword: str):
    """Case-insensitive partial match on DataFrame index. Returns Series or None."""
    kw = keyword.lower()
    for idx in df.index:
        if kw in str(idx).lower():
            return df.loc[idx]
    return None


def _latest_valid_quarter(df: pd.DataFrame) -> pd.Series | None:
    """Return most recent column where quarter_date + 90 days <= today."""
    cutoff = pd.Timestamp.today() - pd.Timedelta(days=LAG_DAYS)
    valid_cols = [c for c in df.columns if pd.Timestamp(c) <= cutoff]
    if not valid_cols:
        return None
    return df[max(valid_cols)]


def _get_scalar(series: pd.Series, keyword: str) -> float | None:
    """Find item by keyword in a Series (index=item names), return scalar float or None."""
    if series is None:
        return None
    kw = keyword.lower()
    for idx in series.index:
        if kw in str(idx).lower():
            val = series.loc[idx]
            return float(val) if pd.notna(val) else None
    return None


def _altman_z(ticker_obj) -> float | None:
    """Compute Altman Z' from yfinance quarterly financials."""
    try:
        bs = ticker_obj.quarterly_balance_sheet
        inc = ticker_obj.quarterly_income_stmt
    except Exception as e:
        logger.warning("yfinance fetch error: %s", e)
        return None

    if bs is None or bs.empty or inc is None or inc.empty:
        return None

    bs_q = _latest_valid_quarter(bs)
    inc_q = _latest_valid_quarter(inc)
    if bs_q is None or inc_q is None:
        return None

    ta     = _get_scalar(bs_q, "total assets")
    ca     = _get_scalar(bs_q, "current assets")
    cl     = _get_scalar(bs_q, "current liabilities")
    re     = _get_scalar(bs_q, "retained earnings")
    bve    = _get_scalar(bs_q, "stockholders equity")
    tl     = _get_scalar(bs_q, "total liabilities")
    op_inc = _get_scalar(inc_q, "operating income")

    if any(v is None for v in [ta, ca, cl, re, bve, tl, op_inc]):
        logger.debug("Missing balance sheet items for Altman Z calculation")
        return None
    if ta == 0 or tl == 0:
        return None

    wc = ca - cl
    z = (6.56 * (wc / ta) + 3.26 * (re / ta) +
         6.72 * (op_inc / ta) + 1.05 * (bve / tl))
    return round(z, 3)


def run_marks_filter(ticker: str) -> dict:
    """
    Returns {"ticker", "verdict", "reason", "credit_spread_ok", "altman_z"}.
    """
    # Step 1: macro credit spread gate
    spread_path = PROJECT_ROOT / "data" / "state" / "macro_credit_spreads.json"
    credit_ok = True
    spread_val = None
    if spread_path.exists():
        data = json.loads(spread_path.read_text())
        spread_val = data.get("value")
        if spread_val is not None and spread_val >= CREDIT_SPREAD_BEARISH:
            credit_ok = False

    if not credit_ok:
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": f"Credit spreads too wide ({spread_val:.2f}% >= {CREDIT_SPREAD_BEARISH:.2f}%)",
                "credit_spread_ok": False, "altman_z": None}

    # Step 2: Altman Z'
    try:
        t = yf.Ticker(ticker)
        z = _altman_z(t)
    except Exception as e:
        logger.warning("Marks [%s] yfinance error: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"Data error: {e}",
                "credit_spread_ok": credit_ok, "altman_z": None}

    if z is None:
        logger.warning("Marks [%s] could not compute Altman Z — missing data", ticker)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": "Altman Z: insufficient data",
                "credit_spread_ok": credit_ok, "altman_z": None}

    if z > ALTMAN_Z_MIN:
        return {"ticker": ticker, "verdict": "BUY",
                "reason": f"Credit spread OK, Altman Z'={z:.2f} > {ALTMAN_Z_MIN}",
                "credit_spread_ok": True, "altman_z": z}
    return {"ticker": ticker, "verdict": "NO_BUY",
            "reason": f"Altman Z'={z:.2f} <= {ALTMAN_Z_MIN} (financial distress threshold)",
            "credit_spread_ok": True, "altman_z": z}
