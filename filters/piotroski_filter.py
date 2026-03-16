# filters/piotroski_filter.py
"""
piotroski_filter.py
-------------------
Piotroski F-Score quality screen using annual financial statements.
BUY only if F-Score >= 6 (out of 9 signals, at least 7 must be computable).

Uses annual statements (income_stmt, cashflow, balance_sheet) from yfinance,
which reliably provides 4 fiscal years — enough for current vs prior year
comparisons. Quarterly data was avoided because yfinance only returns ~4
quarters, making year-over-year signals impossible to compute.

9 signals across 3 groups:
  Profitability : ROA>0, ROA improving, OCF>0, Accruals (OCF/TA > ROA)
  Leverage      : LT debt ratio lower, Current ratio higher, No dilution
  Efficiency    : Gross margin higher, Asset turnover higher
"""
import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

F_SCORE_THRESHOLD = 6
MIN_COMPUTABLE = 7


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _find_row(df: pd.DataFrame, keyword: str):
    """Case-insensitive partial match on DataFrame index. Returns Series or None."""
    kw = keyword.lower()
    for idx in df.index:
        if kw in str(idx).lower():
            return df.loc[idx]
    return None


def _annual_values(df: pd.DataFrame, keyword: str, n: int = 3) -> list[float | None]:
    """
    Return up to n annual values for a row, sorted newest-first.

    Columns are fiscal year-end dates. Returns a list of length n;
    values are float or None if missing/NaN.
    """
    row = _find_row(df, keyword)
    if row is None:
        return [None] * n
    cols = sorted(row.index, reverse=True)
    result = []
    for c in cols[:n]:
        try:
            v = float(row[c])
            result.append(v if not pd.isna(v) else None)
        except Exception:
            result.append(None)
    # Pad with None if fewer than n columns exist
    while len(result) < n:
        result.append(None)
    return result


# ---------------------------------------------------------------------------
# Main filter
# ---------------------------------------------------------------------------

def run_piotroski_filter(ticker: str) -> dict:
    """
    Compute Piotroski F-Score using annual statements and return BUY/NO_BUY verdict.

    Returns
    -------
    {"ticker": str, "verdict": "BUY"|"NO_BUY", "reason": str, "f_score": int}
    """
    try:
        t   = yf.Ticker(ticker)
        inc = t.income_stmt           # annual income statement
        cf  = t.cashflow              # annual cash flow
        bs  = t.balance_sheet         # annual balance sheet
    except Exception as e:
        logger.warning("Piotroski [%s] fetch failed: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"Data error: {e}", "f_score": 0}

    if inc is None or inc.empty or cf is None or cf.empty or bs is None or bs.empty:
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": "No annual financial data available", "f_score": 0}

    signals: dict[str, bool | None] = {}

    try:
        # Unpack 3 years of data: y0=current, y1=prior, y2=two years ago
        ni_y0, ni_y1, _    = _annual_values(inc, "net income")
        ta_y0, ta_y1, ta_y2 = _annual_values(bs,  "total assets")
        ocf_y0, _, _        = _annual_values(cf,   "operating cash flow")

        # Average total assets (denominator for ROA)
        avg_ta_y0 = (ta_y0 + ta_y1) / 2 if (ta_y0 and ta_y1) else ta_y0
        avg_ta_y1 = (ta_y1 + ta_y2) / 2 if (ta_y1 and ta_y2) else ta_y1

        # --- Profitability ---

        # S1: ROA > 0 (current year)
        if ni_y0 is not None and avg_ta_y0:
            signals["S1"] = (ni_y0 / avg_ta_y0) > 0
        else:
            signals["S1"] = None

        # S2: ROA improving year-over-year
        if ni_y0 is not None and avg_ta_y0 and ni_y1 is not None and avg_ta_y1:
            roa_cur = ni_y0 / avg_ta_y0
            roa_pri = ni_y1 / avg_ta_y1
            signals["S2"] = roa_cur > roa_pri
        else:
            signals["S2"] = None

        # S3: Operating cash flow > 0
        signals["S3"] = ocf_y0 > 0 if ocf_y0 is not None else None

        # S4: Accrual ratio — OCF/TA > ROA (cash earnings quality)
        if ocf_y0 is not None and avg_ta_y0 and ni_y0 is not None:
            roa_cur = ni_y0 / avg_ta_y0
            signals["S4"] = (ocf_y0 / avg_ta_y0) > roa_cur
        else:
            signals["S4"] = None

        # --- Leverage / Liquidity / Source of Funds ---

        # S5: LT debt ratio lower (less leveraged than prior year)
        ltd_y0, ltd_y1, _ = _annual_values(bs, "long term debt")
        if (ltd_y0 is not None and ta_y0 and ta_y0 != 0
                and ltd_y1 is not None and ta_y1 and ta_y1 != 0):
            signals["S5"] = (ltd_y0 / ta_y0) < (ltd_y1 / ta_y1)
        else:
            signals["S5"] = None

        # S6: Current ratio higher (more liquid than prior year)
        ca_y0, ca_y1, _ = _annual_values(bs, "current assets")
        cl_y0, cl_y1, _ = _annual_values(bs, "current liabilities")
        if (ca_y0 is not None and cl_y0 and cl_y0 != 0
                and ca_y1 is not None and cl_y1 and cl_y1 != 0):
            signals["S6"] = (ca_y0 / cl_y0) > (ca_y1 / cl_y1)
        else:
            signals["S6"] = None

        # S7: No meaningful dilution (shares current <= prior * 1.02)
        sh_y0, sh_y1, _ = _annual_values(bs, "ordinary shares number")
        if sh_y0 is None or sh_y1 is None:
            sh_y0, sh_y1, _ = _annual_values(bs, "share issued")
        if sh_y0 is not None and sh_y1 is not None and sh_y1 != 0:
            signals["S7"] = sh_y0 <= sh_y1 * 1.02
        else:
            signals["S7"] = None

        # --- Operating Efficiency ---

        gp_y0, gp_y1, _   = _annual_values(inc, "gross profit")
        rev_y0, rev_y1, _ = _annual_values(inc, "total revenue")

        # S8: Gross margin higher
        if (gp_y0 is not None and rev_y0 and rev_y0 != 0
                and gp_y1 is not None and rev_y1 and rev_y1 != 0):
            signals["S8"] = (gp_y0 / rev_y0) > (gp_y1 / rev_y1)
        else:
            signals["S8"] = None

        # S9: Asset turnover higher
        if (rev_y0 is not None and avg_ta_y0 and avg_ta_y0 != 0
                and rev_y1 is not None and avg_ta_y1 and avg_ta_y1 != 0):
            signals["S9"] = (rev_y0 / avg_ta_y0) > (rev_y1 / avg_ta_y1)
        else:
            signals["S9"] = None

    except Exception as e:
        logger.warning("Piotroski [%s] computation error: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": f"Computation error: {e}", "f_score": 0}

    computable = [k for k, v in signals.items() if v is not None]
    passing    = [k for k in computable if signals[k]]
    f_score    = len(passing)

    if len(computable) < MIN_COMPUTABLE:
        logger.warning(
            "Piotroski [%s] only %d/9 signals computable — insufficient data",
            ticker, len(computable),
        )
        return {
            "ticker":  ticker,
            "verdict": "NO_BUY",
            "reason":  f"Insufficient data: only {len(computable)}/9 signals computable",
            "f_score": f_score,
        }

    if f_score >= F_SCORE_THRESHOLD:
        return {
            "ticker":  ticker,
            "verdict": "BUY",
            "reason":  f"F-Score={f_score}/9 ({len(computable)} signals computable)",
            "f_score": f_score,
        }
    return {
        "ticker":  ticker,
        "verdict": "NO_BUY",
        "reason":  f"F-Score={f_score}/9 below threshold ({F_SCORE_THRESHOLD})",
        "f_score": f_score,
    }
