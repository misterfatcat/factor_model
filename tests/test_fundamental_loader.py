"""
test_fundamental_loader.py
--------------------------
Unit tests for data/fundamental_loader.py — sector-aware quality proxy logic.

All tests use synthetic DataFrames to mock yfinance output. No network calls.
"""

import pandas as pd
import pytest

from data.fundamental_loader import (
    _find_row,
    _get_numerator_series,
    _fetch_ticker_yf,
    get_fundamentals,
)


# ---------------------------------------------------------------------------
# Helpers to build synthetic yfinance-style DataFrames
# ---------------------------------------------------------------------------

def _make_income(data: dict, dates=None) -> pd.DataFrame:
    """
    Create a synthetic income statement (index=metrics, columns=dates).
    yfinance returns income.index = row labels, income.columns = quarter dates.
    """
    if dates is None:
        dates = [pd.Timestamp("2024-09-30"), pd.Timestamp("2024-06-30")]
    return pd.DataFrame(data, index=dates).T


def _make_balance(total_assets_vals=None, dates=None) -> pd.DataFrame:
    """Create a synthetic balance sheet with a Total Assets row."""
    if dates is None:
        dates = [pd.Timestamp("2024-09-30"), pd.Timestamp("2024-06-30")]
    if total_assets_vals is None:
        total_assets_vals = [1_000_000, 1_000_000]
    data = {"Total Assets": total_assets_vals}
    return pd.DataFrame(data, index=dates).T


# ---------------------------------------------------------------------------
# _find_row tests
# ---------------------------------------------------------------------------

def test_find_row_case_insensitive():
    income = _make_income({"Gross Profit": [100, 90], "Total Revenue": [200, 180]})
    result = _find_row(income, "gross profit")
    assert result is not None
    assert result.iloc[0] == 100


def test_find_row_missing_returns_none():
    income = _make_income({"Total Revenue": [200, 180]})
    result = _find_row(income, "gross profit")
    assert result is None


# ---------------------------------------------------------------------------
# _get_numerator_series tests
# ---------------------------------------------------------------------------

def test_financials_uses_net_income():
    income = _make_income({"Net Income": [50, 45], "Total Revenue": [200, 180]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("JPM", "Financials", income, balance)
    assert proxy == "ROA"
    assert series is not None
    assert series.iloc[0] == 50


def test_financials_excluded_if_no_net_income():
    income = _make_income({"Total Revenue": [200, 180]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("JPM", "Financials", income, balance)
    assert proxy == "EXCLUDED"
    assert series is None


def test_reit_uses_total_revenue():
    income = _make_income({"Total Revenue": [80, 75]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("PLD", "Real Estate", income, balance)
    assert proxy == "Revenue_A"
    assert series is not None
    assert series.iloc[0] == 80


def test_reit_excluded_if_no_revenue():
    income = _make_income({"Operating Income": [30, 28]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("VNO", "Real Estate", income, balance)
    assert proxy == "EXCLUDED"
    assert series is None


def test_other_sector_gp_first():
    income = _make_income({
        "Gross Profit": [300, 280],
        "Total Revenue": [500, 460],
        "Cost Of Revenue": [200, 180],
    })
    balance = _make_balance()
    proxy, series = _get_numerator_series("AAPL", "Information Technology", income, balance)
    assert proxy == "GP_A"
    assert series.iloc[0] == 300


def test_other_sector_computed_gp():
    """No Gross Profit row; Revenue - COGS fallback."""
    income = _make_income({
        "Total Revenue": [500, 460],
        "Cost Of Revenue": [200, 180],
    })
    balance = _make_balance()
    proxy, series = _get_numerator_series("AMZN", "Consumer Discretionary", income, balance)
    assert proxy == "GP_A"
    # Computed: 500 - 200 = 300 for first quarter
    assert series.iloc[0] == pytest.approx(300)


def test_other_sector_oi_fallback():
    """No GP or Revenue/COGS; falls back to Operating Income."""
    income = _make_income({"Operating Income": [40, 35]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("XYZ", "Industrials", income, balance)
    assert proxy == "OperatingIncome_A"
    assert series.iloc[0] == 40


def test_other_sector_excluded():
    """Nothing useful in income statement."""
    income = _make_income({"Some Other Line": [10, 9]})
    balance = _make_balance()
    proxy, series = _get_numerator_series("QS", "Industrials", income, balance)
    assert proxy == "EXCLUDED"
    assert series is None


# ---------------------------------------------------------------------------
# _fetch_ticker_yf tests (via monkeypatching yfinance)
# ---------------------------------------------------------------------------

def _make_ticker_mock(income_data, balance_data=None, dates=None):
    """Return a mock yf.Ticker object with synthetic statements."""
    if dates is None:
        dates = [pd.Timestamp("2024-09-30"), pd.Timestamp("2024-06-30")]
    income = _make_income(income_data, dates)
    balance = _make_balance(balance_data, dates) if balance_data else _make_balance(dates=dates)

    class MockTicker:
        quarterly_income_stmt = income
        quarterly_balance_sheet = balance

    return MockTicker()


def test_fetch_ticker_yf_financials_roa(monkeypatch):
    """Financials sector: uses Net Income / Total Assets, proxy='ROA'."""
    mock = _make_ticker_mock(
        income_data={"Net Income": [50_000, 45_000]},
        balance_data=[1_000_000, 1_000_000],
    )
    monkeypatch.setattr("data.fundamental_loader.yf.Ticker", lambda t: mock)

    result = _fetch_ticker_yf("JPM", sector="Financials")
    assert result is not None
    assert not result.empty
    assert (result["quality_proxy_used"] == "ROA").all()
    # gp_to_assets = net_income / total_assets = 50_000 / 1_000_000 = 0.05
    assert result["gp_to_assets"].iloc[0] == pytest.approx(0.05)
    # gross_profit stores the actual numerator
    assert result["gross_profit"].iloc[0] == pytest.approx(50_000)


def test_fetch_ticker_yf_reit_revenue(monkeypatch):
    """Real Estate sector: uses Total Revenue / Total Assets, proxy='Revenue_A'."""
    mock = _make_ticker_mock(
        income_data={"Total Revenue": [80_000, 75_000]},
        balance_data=[1_000_000, 1_000_000],
    )
    monkeypatch.setattr("data.fundamental_loader.yf.Ticker", lambda t: mock)

    result = _fetch_ticker_yf("PLD", sector="Real Estate")
    assert result is not None
    assert (result["quality_proxy_used"] == "Revenue_A").all()
    assert result["gp_to_assets"].iloc[0] == pytest.approx(0.08)


def test_fetch_ticker_yf_it_gp_first(monkeypatch):
    """IT sector with Gross Profit available -> proxy='GP_A'."""
    mock = _make_ticker_mock(
        income_data={"Gross Profit": [300_000, 280_000], "Total Revenue": [500_000, 460_000]},
        balance_data=[1_000_000, 1_000_000],
    )
    monkeypatch.setattr("data.fundamental_loader.yf.Ticker", lambda t: mock)

    result = _fetch_ticker_yf("AAPL", sector="Information Technology")
    assert result is not None
    assert (result["quality_proxy_used"] == "GP_A").all()
    assert result["gp_to_assets"].iloc[0] == pytest.approx(0.30)


def test_fetch_ticker_yf_excluded_returns_none(monkeypatch):
    """No usable metric -> _fetch_ticker_yf returns None."""
    mock = _make_ticker_mock(
        income_data={"Some Other Line": [10, 9]},
        balance_data=[1_000_000, 1_000_000],
    )
    monkeypatch.setattr("data.fundamental_loader.yf.Ticker", lambda t: mock)

    result = _fetch_ticker_yf("QS", sector="Industrials")
    assert result is None


# ---------------------------------------------------------------------------
# Backward compat: old cache without quality_proxy_used
# ---------------------------------------------------------------------------

def test_backward_compat_old_cache(tmp_path):
    """
    Old Parquet without 'quality_proxy_used' column should load fine
    and have the column filled with 'GP_A'.
    """
    import json

    old_df = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "period_end": [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-04-01")],
        "available_date": [pd.Timestamp("2023-04-01"), pd.Timestamp("2023-07-01")],
        "gross_profit": [100.0, 110.0],
        "total_assets": [500.0, 520.0],
        "gp_to_assets": [0.20, 0.2115],
    })
    cache_dir = tmp_path / "fundamentals"
    cache_dir.mkdir()
    old_df.to_parquet(cache_dir / "fundamentals_yfinance.parquet", index=False)

    # Write a fresh meta so it doesn't expire
    meta = {"fetched_at": pd.Timestamp.today().isoformat()}
    with open(cache_dir / "fundamentals_yfinance_meta.json", "w") as f:
        json.dump(meta, f)

    result = get_fundamentals(["AAA"], source="yfinance", cache_dir=cache_dir)
    assert "quality_proxy_used" in result.columns
    assert (result["quality_proxy_used"] == "GP_A").all()
