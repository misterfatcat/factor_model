# filters/ackman_filter.py
"""
ackman_filter.py
----------------
Bill Ackman quality screen.
BUY only if:
  1. ROIC = Operating Income / (Total Assets - Current Liabilities) > 15%
  2. Debt/EBITDA < 3x  (Debt = Short Term Debt + Long Term Debt)

90-day publication lag on quarterly data.
"""
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent

ROIC_MIN = 0.15
DEBT_EBITDA_MAX = 3.0
LAG_DAYS = 90


def _find_row(df: pd.DataFrame, keyword: str):
    kw = keyword.lower()
    for idx in df.index:
        if kw in str(idx).lower():
            return df.loc[idx]
    return None


def _latest_valid_quarter(df: pd.DataFrame) -> pd.Series | None:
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


def run_ackman_filter(ticker: str) -> dict:
    """
    Returns {"ticker", "verdict", "reason", "roic", "debt_ebitda"}.
    """
    try:
        t = yf.Ticker(ticker)
        bs = t.quarterly_balance_sheet
        inc = t.quarterly_income_stmt
    except Exception as e:
        logger.warning("Ackman [%s] fetch failed: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"Data error: {e}",
                "roic": None, "debt_ebitda": None}

    if bs is None or bs.empty or inc is None or inc.empty:
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": "No financial data available",
                "roic": None, "debt_ebitda": None}

    bs_q  = _latest_valid_quarter(bs)
    inc_q = _latest_valid_quarter(inc)
    if bs_q is None or inc_q is None:
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": "No quarter within 90-day publication lag",
                "roic": None, "debt_ebitda": None}

    ta      = _get_scalar(bs_q, "total assets")
    cl      = _get_scalar(bs_q, "current liabilities")
    op_inc  = _get_scalar(inc_q, "operating income")
    ebitda  = _get_scalar(inc_q, "ebitda")
    st_debt = _get_scalar(bs_q, "short term debt") or _get_scalar(bs_q, "current debt") or 0.0
    lt_debt = _get_scalar(bs_q, "long term debt") or 0.0
    total_debt = (st_debt or 0.0) + (lt_debt or 0.0)

    missing = [k for k, v in [("Total Assets", ta), ("Current Liabilities", cl),
                               ("Operating Income", op_inc), ("EBITDA", ebitda)] if v is None]
    if missing:
        logger.warning("Ackman [%s] missing: %s", ticker, missing)
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": f"Missing data: {', '.join(missing)}",
                "roic": None, "debt_ebitda": None}

    invested_capital = ta - cl
    roic = (op_inc / invested_capital) if invested_capital != 0 else None
    debt_ebitda = (total_debt / ebitda) if ebitda and ebitda != 0 else None

    roic_ok = roic is not None and roic > ROIC_MIN
    debt_ok = debt_ebitda is None or debt_ebitda < DEBT_EBITDA_MAX

    reasons = []
    if roic is not None:
        reasons.append(f"ROIC={roic:.1%} {'✓' if roic_ok else '✗'}")
    if debt_ebitda is not None:
        reasons.append(f"Debt/EBITDA={debt_ebitda:.1f}x {'✓' if debt_ok else '✗'}")

    verdict = "BUY" if roic_ok and debt_ok else "NO_BUY"
    return {"ticker": ticker, "verdict": verdict, "reason": "; ".join(reasons),
            "roic": round(roic, 4) if roic is not None else None,
            "debt_ebitda": round(debt_ebitda, 2) if debt_ebitda is not None else None}
