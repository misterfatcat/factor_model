"""
test_screener.py
----------------
Tests for screener/monthly_screen.py :: write_excel(), _add_trailing_returns()
"""

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from screener.monthly_screen import (
    HEADER_LABELS,
    _add_drawdown_52w,
    _add_momentum_direction,
    _add_trailing_returns,
    write_excel,
)

EARNINGS_COLS = ["next_earnings_date", "earnings_confirmed", "earnings_soon"]


@pytest.fixture
def summary_df():
    """Synthetic summary matching run_screener() output schema."""
    n = 10
    rng = np.random.default_rng(42)
    scores = rng.random(n)
    order = np.argsort(-scores)  # descending

    data = {
        "composite_rank_display": range(1, n + 1),
        "ticker": [f"T{i:02d}" for i in order],
        "company_name": [f"Company T{i:02d}" for i in order],
        "sector": ["Technology"] * n,
        "exchange": ["NYSE"] * n,
        "composite_score": np.sort(scores)[::-1],
        "momentum_score": rng.random(n).round(4),
        "quality_score": rng.random(n).round(4),
        "composite_rank": pd.array(range(1, n + 1), dtype="Int64"),
        "momentum_rank": pd.array(range(1, n + 1), dtype="Int64"),
        "quality_rank": pd.array(range(1, n + 1), dtype="Int64"),
        "quintile": [5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0],
        "trailing_12m_return": rng.random(n).round(4),
        "market_cap_m": (rng.random(n) * 1000 + 500).round(1),
    }
    df = pd.DataFrame(data)
    return df


def test_write_excel_creates_file(tmp_path, summary_df):
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    assert output_path.exists()


def test_write_excel_sheet_names(tmp_path, summary_df):
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    wb = load_workbook(output_path)
    assert {"All Stocks", "Top 100"} == set(wb.sheetnames)


def test_top_sheet_row_count(tmp_path, summary_df):
    """Top 100 sheet has ≤ 100 data rows (header excluded)."""
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    wb = load_workbook(output_path)
    ws = wb["Top 100"]
    data_rows = ws.max_row - 1  # subtract header
    assert data_rows <= 100


def test_all_stocks_full_data(tmp_path, summary_df):
    """All Stocks sheet row count == len(summary_df)."""
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    wb = load_workbook(output_path)
    ws = wb["All Stocks"]
    data_rows = ws.max_row - 1
    assert data_rows == len(summary_df)


def test_header_labels_match_spec(tmp_path, summary_df):
    """Row 1 header cells match the HEADER_LABELS display names."""
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    wb = load_workbook(output_path)
    ws = wb["All Stocks"]
    sheet_headers = {ws.cell(1, c).value for c in range(1, ws.max_column + 1)}

    # Each column in summary_df that has a HEADER_LABELS mapping
    # should appear in the sheet with its display name
    for col in summary_df.columns:
        if col in HEADER_LABELS:
            assert HEADER_LABELS[col] in sheet_headers, (
                f"Expected header '{HEADER_LABELS[col]}' not found in sheet"
            )


def test_all_stocks_no_earnings_columns(tmp_path, summary_df):
    """'Next Earnings Date' must not appear in the All Stocks sheet."""
    output_path = tmp_path / "test_screen.xlsx"
    write_excel(summary_df, output_path)
    wb = load_workbook(output_path)
    ws = wb["All Stocks"]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    assert "Next Earnings Date" not in headers


def test_trailing_return_formula(prices):
    """
    300-row prices: computed 12M return == prices.iloc[-1] / prices.iloc[-253] - 1.
    """
    summary = pd.DataFrame({"ticker": prices.columns.tolist()})
    result = _add_trailing_returns(summary, prices)

    expected = prices.iloc[-1] / prices.iloc[-253] - 1

    for ticker in prices.columns:
        assert result.loc[result["ticker"] == ticker, "trailing_12m_return"].values[0] == pytest.approx(
            expected[ticker], abs=1e-9
        )


def test_trailing_return_nan_short_history():
    """Fewer than 253 rows of prices → all-NaN trailing return column."""
    dates = pd.bdate_range("2022-01-03", periods=252)  # exactly 252 < 253
    prices = pd.DataFrame(
        np.ones((252, 3)) * 100, index=dates, columns=["A", "B", "C"]
    )
    summary = pd.DataFrame({"ticker": ["A", "B", "C"]})
    result = _add_trailing_returns(summary, prices)
    assert result["trailing_12m_return"].isna().all()


# ---------------------------------------------------------------------------
# _add_drawdown_52w
# ---------------------------------------------------------------------------

def test_drawdown_52w_at_all_time_high():
    """Stock trading exactly at its 52-week high → drawdown == 0.0."""
    dates = pd.bdate_range("2022-01-03", periods=252)
    # Prices rise monotonically — current price IS the 52-week high
    prices = pd.DataFrame(
        {"A": np.linspace(90, 100, 252), "B": np.linspace(80, 90, 252)},
        index=dates,
    )
    summary = pd.DataFrame({"ticker": ["A", "B"]})
    result = _add_drawdown_52w(summary, prices)
    assert result.loc[result["ticker"] == "A", "drawdown_52w"].values[0] == pytest.approx(0.0, abs=1e-6)
    assert result.loc[result["ticker"] == "B", "drawdown_52w"].values[0] == pytest.approx(0.0, abs=1e-6)


def test_drawdown_52w_known_value():
    """Peak price 100, current price 80 → drawdown == -0.20."""
    dates = pd.bdate_range("2022-01-03", periods=252)
    # First half: rise to 100; second half: fall to 80
    prices_a = np.concatenate([np.linspace(50, 100, 126), np.linspace(99, 80, 126)])
    prices = pd.DataFrame({"A": prices_a}, index=dates)
    summary = pd.DataFrame({"ticker": ["A"]})
    result = _add_drawdown_52w(summary, prices)
    assert result.loc[result["ticker"] == "A", "drawdown_52w"].values[0] == pytest.approx(-0.20, abs=1e-3)


def test_drawdown_52w_negative_or_zero():
    """All drawdown values must be ≤ 0 (current price can't exceed rolling high)."""
    dates = pd.bdate_range("2022-01-03", periods=252)
    rng = np.random.default_rng(99)
    prices = pd.DataFrame(
        rng.uniform(50, 200, (252, 4)), index=dates, columns=["A", "B", "C", "D"]
    )
    summary = pd.DataFrame({"ticker": ["A", "B", "C", "D"]})
    result = _add_drawdown_52w(summary, prices)
    assert (result["drawdown_52w"].dropna() <= 0.0).all()


def test_drawdown_52w_short_history():
    """Single-row prices → all-NaN (len < 2 guard)."""
    dates = pd.bdate_range("2022-01-03", periods=1)
    prices = pd.DataFrame({"A": [100.0]}, index=dates)
    summary = pd.DataFrame({"ticker": ["A"]})
    result = _add_drawdown_52w(summary, prices)
    assert result["drawdown_52w"].isna().all()


# ---------------------------------------------------------------------------
# _add_momentum_direction
# ---------------------------------------------------------------------------

def _make_mom_rank(tickers, n_rows=50):
    """Helper: uniform 0-1 momentum rank DataFrame."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2022-01-03", periods=n_rows)
    return pd.DataFrame(rng.uniform(0, 1, (n_rows, len(tickers))), index=dates, columns=tickers)


def test_momentum_direction_accelerating():
    """Ticker whose rank rose >0.05 → 'Accelerating'."""
    dates = pd.bdate_range("2022-01-03", periods=30)
    # A rises from 0.20 to 0.90 — change = +0.70 >> 0.05
    rank_data = pd.DataFrame(
        {"A": np.linspace(0.20, 0.90, 30), "B": np.linspace(0.50, 0.52, 30)},
        index=dates,
    )
    summary = pd.DataFrame({"ticker": ["A", "B"]})
    result = _add_momentum_direction(summary, rank_data)
    assert result.loc[result["ticker"] == "A", "momentum_direction"].values[0] == "Accelerating"


def test_momentum_direction_decelerating():
    """Ticker whose rank fell >0.05 → 'Decelerating'."""
    dates = pd.bdate_range("2022-01-03", periods=30)
    rank_data = pd.DataFrame(
        {"A": np.linspace(0.90, 0.20, 30)},  # falls by 0.70
        index=dates,
    )
    summary = pd.DataFrame({"ticker": ["A"]})
    result = _add_momentum_direction(summary, rank_data)
    assert result.loc[result["ticker"] == "A", "momentum_direction"].values[0] == "Decelerating"


def test_momentum_direction_stable():
    """Ticker whose rank changed ≤0.05 → 'Stable'."""
    dates = pd.bdate_range("2022-01-03", periods=30)
    rank_data = pd.DataFrame(
        {"A": np.linspace(0.50, 0.53, 30)},  # change = 0.03 < 0.05
        index=dates,
    )
    summary = pd.DataFrame({"ticker": ["A"]})
    result = _add_momentum_direction(summary, rank_data)
    assert result.loc[result["ticker"] == "A", "momentum_direction"].values[0] == "Stable"


def test_momentum_direction_empty_mom_rank():
    """Empty mom_rank → momentum_direction column is all empty strings."""
    summary = pd.DataFrame({"ticker": ["A", "B"]})
    empty_rank = pd.DataFrame()
    result = _add_momentum_direction(summary, empty_rank)
    assert (result["momentum_direction"] == "").all()


def test_momentum_direction_single_row():
    """Single-row mom_rank (len < 2) → all empty strings."""
    dates = pd.bdate_range("2022-01-03", periods=1)
    rank_data = pd.DataFrame({"A": [0.5]}, index=dates)
    summary = pd.DataFrame({"ticker": ["A"]})
    result = _add_momentum_direction(summary, rank_data)
    assert (result["momentum_direction"] == "").all()
