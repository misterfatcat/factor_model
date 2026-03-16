import json
import pandas as pd
import pytest
from filters.marks_filter import run_marks_filter, ALTMAN_Z_MIN


def _make_bs(ta=1000, ca=300, cl=150, re=200, bve=400, tl=600):
    """Synthetic quarterly balance sheet in yfinance shape (index=items, columns=dates)."""
    data = {
        "Total Assets": ta, "Current Assets": ca, "Current Liabilities": cl,
        "Retained Earnings": re, "Stockholders Equity": bve,
        "Total Liabilities Net Minority Interest": tl,
    }
    # yfinance: index=item names, columns=quarter dates (most recent first)
    return pd.DataFrame(data, index=[pd.Timestamp("2025-09-30")]).T


def _make_inc(op_inc=120):
    data = {"Operating Income": op_inc}
    return pd.DataFrame(data, index=[pd.Timestamp("2025-09-30")]).T


def test_buy_when_spread_ok_and_z_high(mocker, tmp_path):
    spread_json = {"signal": "BULLISH", "conviction": 60, "value": 3.0,
                   "rationale": "", "as_of": "2026-03-12"}
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "macro_credit_spreads.json").write_text(json.dumps(spread_json))
    mocker.patch("filters.marks_filter.PROJECT_ROOT", tmp_path)

    mock_ticker = mocker.Mock()
    mock_ticker.quarterly_balance_sheet = _make_bs()
    mock_ticker.quarterly_income_stmt = _make_inc()
    mocker.patch("filters.marks_filter.yf.Ticker", return_value=mock_ticker)

    result = run_marks_filter("AAPL")
    # Z = 6.56*(150/1000) + 3.26*(200/1000) + 6.72*(120/1000) + 1.05*(400/600)
    # Z ≈ 0.984 + 0.652 + 0.806 + 0.700 = 3.14 → BUY
    assert result["verdict"] == "BUY"
    assert result["altman_z"] > ALTMAN_Z_MIN


def test_no_buy_when_spread_wide(mocker, tmp_path):
    spread_json = {"signal": "BEARISH", "conviction": 80, "value": 6.0,
                   "rationale": "", "as_of": "2026-03-12"}
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "macro_credit_spreads.json").write_text(json.dumps(spread_json))
    mocker.patch("filters.marks_filter.PROJECT_ROOT", tmp_path)
    result = run_marks_filter("JPM")
    assert result["verdict"] == "NO_BUY"
    assert result["credit_spread_ok"] is False


def test_no_buy_when_z_low(mocker, tmp_path):
    spread_json = {"value": 3.0, "signal": "BULLISH", "conviction": 60,
                   "rationale": "", "as_of": "2026-03-12"}
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "macro_credit_spreads.json").write_text(json.dumps(spread_json))
    mocker.patch("filters.marks_filter.PROJECT_ROOT", tmp_path)
    # Distressed balance sheet: high liabilities, negative retained earnings, low equity
    mock_ticker = mocker.Mock()
    mock_ticker.quarterly_balance_sheet = _make_bs(ta=1000, ca=50, cl=400, re=-300, bve=10, tl=990)
    mock_ticker.quarterly_income_stmt = _make_inc(op_inc=5)
    mocker.patch("filters.marks_filter.yf.Ticker", return_value=mock_ticker)
    result = run_marks_filter("WEAK")
    assert result["verdict"] == "NO_BUY"
