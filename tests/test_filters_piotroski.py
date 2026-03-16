"""
test_filters_piotroski.py
--------------------------
Tests for filters/piotroski_filter.py.

Uses 3-column annual statements (income_stmt, cashflow, balance_sheet)
matching yfinance's annual data format: index=item names, columns=fiscal year-end dates.
  y0 = most recent fiscal year (e.g. 2025-12-31)
  y1 = prior fiscal year      (e.g. 2024-12-31)
  y2 = two years ago          (e.g. 2023-12-31)
"""
import logging

import pandas as pd
import pytest

from filters.piotroski_filter import (
    F_SCORE_THRESHOLD,
    MIN_COMPUTABLE,
    run_piotroski_filter,
)

# Three fiscal year-end dates, most recent first
YEARS = [
    pd.Timestamp("2025-12-31"),
    pd.Timestamp("2024-12-31"),
    pd.Timestamp("2023-12-31"),
]


def _make_stmt(items: dict) -> pd.DataFrame:
    """yfinance annual style: index = item names, columns = year Timestamps."""
    return pd.DataFrame(items, index=YEARS).T


def _all_pass_fixtures():
    """
    Annual financial data where all 9 Piotroski signals pass.

    Signal arithmetic (y0=current, y1=prior, y2=two-years-ago):
      avg_ta_y0 = (5000+5000)/2 = 5000
      avg_ta_y1 = (5000+5000)/2 = 5000

      S1: ROA_y0 = 1000/5000 = 0.20 > 0                         ✓
      S2: ROA_y0 = 0.20 > ROA_y1 = 900/5000 = 0.18              ✓
      S3: OCF_y0 = 1400 > 0                                      ✓
      S4: OCF_y0/avg_ta = 1400/5000=0.28 > ROA_y0=0.20          ✓
      S5: LT_debt ratio: 500/5000=0.10 < 600/5000=0.12          ✓
      S6: Current ratio: 2000/800=2.50 > 1500/700=2.14          ✓
      S7: shares_y0=1000 <= shares_y1*1.02=1020                 ✓
      S8: Gross margin: 2600/6800=0.382 > 2100/5800=0.362       ✓
      S9: Asset turnover: 6800/5000=1.36 > 5800/5000=1.16       ✓
    """
    inc = _make_stmt({
        "Net Income":    [1000, 900, 800],
        "Gross Profit":  [2600, 2100, 1800],
        "Total Revenue": [6800, 5800, 5000],
    })
    cf = _make_stmt({"Operating Cash Flow": [1400, 1200, 1000]})
    bs = _make_stmt({
        "Total Assets":           [5000, 5000, 5000],
        "Long Term Debt":         [500, 600, 700],
        "Current Assets":         [2000, 1500, 1000],
        "Current Liabilities":    [800, 700, 600],
        "Ordinary Shares Number": [1000, 1000, 1000],
    })
    return inc, cf, bs


def _low_score_fixtures():
    """
    Annual data where only 4 signals pass (S3, S4, S6, S7) → f_score = 4 < 6.

    Failing:
      S1: net_income_y0 = -1000 → ROA < 0
      S2: ROA_y0 = -0.20 < ROA_y1 = 0.18
      S5: LT debt ratio increased: 600/5000=0.12 > 500/5000=0.10
      S8: Gross margin dropped: 400/5400=0.074 < 2100/7000=0.30
      S9: Asset turnover dropped: 5400/5000=1.08 < 7000/5000=1.40
    Passing:
      S3: OCF_y0 = 1400 > 0
      S4: OCF/TA = 0.28 > ROA = -0.20  (positive beats negative)
      S6: Current ratio: 2000/800=2.50 > 1500/700=2.14
      S7: No dilution
    """
    inc = _make_stmt({
        "Net Income":    [-1000, 900, 800],
        "Gross Profit":  [400, 2100, 1800],
        "Total Revenue": [5400, 7000, 5000],
    })
    cf = _make_stmt({"Operating Cash Flow": [1400, 1200, 1000]})
    bs = _make_stmt({
        "Total Assets":           [5000, 5000, 5000],
        "Long Term Debt":         [600, 500, 400],
        "Current Assets":         [2000, 1500, 1000],
        "Current Liabilities":    [800, 700, 600],
        "Ordinary Shares Number": [1000, 1000, 1000],
    })
    return inc, cf, bs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_buy_when_f_score_high(mocker):
    """All 9 signals pass → BUY, f_score in [6, 9]."""
    inc, cf, bs = _all_pass_fixtures()
    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    result = run_piotroski_filter("AAPL")

    assert result["verdict"] == "BUY"
    assert 6 <= result["f_score"] <= 9
    assert result["ticker"] == "AAPL"


def test_no_buy_when_f_score_low(mocker):
    """Only 4 signals pass → NO_BUY, f_score = 4."""
    inc, cf, bs = _low_score_fixtures()
    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    result = run_piotroski_filter("WEAK")

    assert result["verdict"] == "NO_BUY"
    assert result["f_score"] < F_SCORE_THRESHOLD


def test_insufficient_computable_signals(mocker, caplog):
    """
    When < MIN_COMPUTABLE signals are computable → NO_BUY with a warning.
    Setting LT debt, current liabilities, and shares to NaN disables S5, S6, S7
    → only 6 computable signals < 7 threshold.
    """
    inc, cf, bs = _all_pass_fixtures()

    nan_row = [float("nan")] * 3
    bs.loc["Long Term Debt"]          = nan_row
    bs.loc["Current Liabilities"]     = nan_row
    bs.loc["Ordinary Shares Number"]  = nan_row

    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    with caplog.at_level(logging.WARNING, logger="filters.piotroski_filter"):
        result = run_piotroski_filter("SPARSE")

    assert result["verdict"] == "NO_BUY"
    assert "Insufficient data" in result["reason"] or "insufficient" in result["reason"].lower()
    assert result["f_score"] < MIN_COMPUTABLE


def test_profitability_signals(mocker):
    """
    ROA, OCF, accruals (S1-S4) computed correctly with known annual values.
      S1: ROA = 1000/5000 = 0.20 > 0  ✓
      S2: ROA_y0=0.20 > ROA_y1=0.18   ✓
      S3: OCF = 1400 > 0               ✓
      S4: OCF/TA = 0.28 > ROA = 0.20  ✓
    """
    inc, cf, bs = _all_pass_fixtures()
    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    result = run_piotroski_filter("AAPL")
    assert result["f_score"] == 9
    assert result["verdict"] == "BUY"


def test_leverage_signals(mocker):
    """
    LT debt ratio, current ratio, shares dilution (S5-S7) computed correctly.

    Using all-pass data:
      S5: 500/5000=0.10 < 600/5000=0.12  ✓
      S6: 2000/800=2.50 > 1500/700=2.14  ✓
      S7: 1000 <= 1000*1.02=1020          ✓
    """
    inc, cf, bs = _all_pass_fixtures()
    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    result = run_piotroski_filter("AAPL")
    assert result["f_score"] == 9

    # Now flip S7: dilute shares by >2%
    inc2, cf2, bs2 = _all_pass_fixtures()
    bs2.loc["Ordinary Shares Number"] = [1100, 1000, 1000]
    mock_t2 = mocker.Mock()
    mock_t2.income_stmt   = inc2
    mock_t2.cashflow      = cf2
    mock_t2.balance_sheet = bs2
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t2)

    result2 = run_piotroski_filter("DILUTED")
    # S7 fails: 1100 > 1000*1.02=1020
    assert result2["f_score"] == 8


def test_efficiency_signals(mocker):
    """
    Gross margin, asset turnover (S8, S9) computed correctly.

    Using all-pass data:
      S8: gm_y0=2600/6800=0.382 > gm_y1=2100/5800=0.362  ✓
      S9: at_y0=6800/5000=1.36 > at_y1=5800/5000=1.16    ✓
    """
    inc, cf, bs = _all_pass_fixtures()
    mock_t = mocker.Mock()
    mock_t.income_stmt   = inc
    mock_t.cashflow      = cf
    mock_t.balance_sheet = bs
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t)

    result = run_piotroski_filter("AAPL")
    assert result["f_score"] == 9

    # Flip S8: drop gross profit in current year → margin falls
    inc2, cf2, bs2 = _all_pass_fixtures()
    inc2.loc["Gross Profit"] = [400, 2100, 1800]
    mock_t2 = mocker.Mock()
    mock_t2.income_stmt   = inc2
    mock_t2.cashflow      = cf2
    mock_t2.balance_sheet = bs2
    mocker.patch("filters.piotroski_filter.yf.Ticker", return_value=mock_t2)

    result2 = run_piotroski_filter("MARGINS_FELL")
    # S8 fails: 400/6800=0.059 < 2100/5800=0.362
    assert result2["f_score"] == 8


def test_data_error_returns_no_buy(mocker):
    """Exception during yfinance fetch → NO_BUY with f_score=0."""
    mocker.patch(
        "filters.piotroski_filter.yf.Ticker",
        side_effect=RuntimeError("network timeout"),
    )

    result = run_piotroski_filter("ERR")

    assert result["verdict"] == "NO_BUY"
    assert result["f_score"] == 0
    assert "Data error" in result["reason"]
