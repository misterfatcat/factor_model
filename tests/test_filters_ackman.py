import pandas as pd
import pytest
from filters.ackman_filter import run_ackman_filter


def _make_bs(ta=1000, cl=200, st_debt=50, lt_debt=100):
    data = {"Total Assets": ta, "Current Liabilities": cl,
            "Short Term Debt": st_debt, "Long Term Debt": lt_debt}
    return pd.DataFrame(data, index=[pd.Timestamp("2025-09-30")]).T


def _make_inc(op_inc=200, ebitda=300):
    data = {"Operating Income": op_inc, "Ebitda": ebitda}
    return pd.DataFrame(data, index=[pd.Timestamp("2025-09-30")]).T


def test_buy_when_roic_high_and_debt_low(mocker):
    mock_ticker = mocker.Mock()
    mock_ticker.quarterly_balance_sheet = _make_bs(ta=1000, cl=200)   # IC = 800
    mock_ticker.quarterly_income_stmt = _make_inc(op_inc=200, ebitda=300)
    # ROIC = 200/800 = 25% > 15%; Debt/EBITDA = 150/300 = 0.5 < 3
    mocker.patch("filters.ackman_filter.yf.Ticker", return_value=mock_ticker)
    result = run_ackman_filter("AAPL")
    assert result["verdict"] == "BUY"
    assert result["roic"] == pytest.approx(0.25, abs=1e-3)


def test_no_buy_when_roic_low(mocker):
    mock_ticker = mocker.Mock()
    mock_ticker.quarterly_balance_sheet = _make_bs(ta=1000, cl=200)
    mock_ticker.quarterly_income_stmt = _make_inc(op_inc=50, ebitda=300)
    # ROIC = 50/800 = 6.25% < 15%
    mocker.patch("filters.ackman_filter.yf.Ticker", return_value=mock_ticker)
    result = run_ackman_filter("LOW_ROIC")
    assert result["verdict"] == "NO_BUY"


def test_no_buy_when_debt_high(mocker):
    mock_ticker = mocker.Mock()
    mock_ticker.quarterly_balance_sheet = _make_bs(ta=1000, cl=200, st_debt=200, lt_debt=800)
    mock_ticker.quarterly_income_stmt = _make_inc(op_inc=200, ebitda=100)
    # Debt/EBITDA = 1000/100 = 10x
    mocker.patch("filters.ackman_filter.yf.Ticker", return_value=mock_ticker)
    result = run_ackman_filter("DEBT_HEAVY")
    assert result["verdict"] == "NO_BUY"


def test_data_error_returns_no_buy(mocker):
    mocker.patch("filters.ackman_filter.yf.Ticker", side_effect=RuntimeError("timeout"))
    result = run_ackman_filter("ERR")
    assert result["verdict"] == "NO_BUY"
