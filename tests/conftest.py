"""
conftest.py
-----------
Shared pytest fixtures for the Russell Factor Model test suite.
All fixtures are synthetic / in-memory — no network calls.
"""

import io

import numpy as np
import pandas as pd
import pytest


TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
N_ROWS = 300


@pytest.fixture
def prices():
    """
    300 business days of synthetic prices for 6 tickers.
    Geometric random walk seeded at 42, starting at 100.
    300 rows satisfies the MIN_OBS=200 guard for the last ~100 rows.
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=N_ROWS)
    daily_returns = rng.normal(0.0003, 0.012, (N_ROWS, len(TICKERS)))
    log_prices = np.cumsum(daily_returns, axis=0)
    price_values = 100.0 * np.exp(log_prices)
    return pd.DataFrame(price_values, index=dates, columns=TICKERS)


@pytest.fixture
def fund_df():
    """
    Long-format fundamentals for 4 tickers (EEE, FFF deliberately absent).
    4 quarterly rows per ticker; available_date = period_end + 90 days.
    GP/A values: AAA=0.40, BBB=0.20, CCC=0.55, DDD=0.10.
    """
    gpa_values = {"AAA": 0.40, "BBB": 0.20, "CCC": 0.55, "DDD": 0.10}
    records = []
    for ticker, gpa in gpa_values.items():
        for q in range(4):
            period_end = pd.Timestamp("2022-01-01") + pd.DateOffset(months=3 * q)
            available_date = period_end + pd.Timedelta(days=90)
            records.append(
                {
                    "ticker": ticker,
                    "period_end": period_end,
                    "available_date": available_date,
                    "gp_to_assets": gpa,
                }
            )
    df = pd.DataFrame(records)
    df["available_date"] = pd.to_datetime(df["available_date"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df


@pytest.fixture
def universe_df():
    """
    6-row universe matching the prices tickers.
    4 NYSE, 2 NASDAQ (tests NYSE breakpoint + fallback path).
    market_value_usd varies from 5B down to 1B.
    """
    return pd.DataFrame(
        {
            "ticker": TICKERS,
            "company_name": [f"Company {t}" for t in TICKERS],
            "sector": ["Technology"] * 6,
            "exchange": ["NYSE", "NYSE", "NYSE", "NYSE", "NASDAQ", "NASDAQ"],
            "market_value_usd": [5e9, 4e9, 3e9, 2e9, 1.5e9, 1e9],
        }
    )


@pytest.fixture
def universe_csv(tmp_path):
    """
    Writes a fake iShares-format CSV with 9 blank header lines,
    then real data. Tests the real load_universe() file-parsing path.
    Includes: equity rows, a BRKB→BRK-B remap row, a non-equity row.
    """
    csv_path = tmp_path / "test_universe.csv"
    lines = []
    # 9 blank header rows (iShares metadata lines)
    for _ in range(9):
        lines.append("")
    # Actual header row (row 10 after skiprows=9)
    lines.append("Ticker,Name,Asset Class,Market Value,Sector,Exchange")
    # Equity data rows
    lines.append("AAA,Company AAA,Equity,5000000000,Technology,NYSE")
    lines.append("BBB,Company BBB,Equity,4000000000,Technology,NYSE")
    lines.append("BRKB,Berkshire Hathaway,Equity,3000000000,Financials,NYSE")
    # Non-equity row (should be filtered out)
    lines.append("XYZ,Some ETF,Money Market,1000000000,Financials,NYSE")
    csv_path.write_text("\n".join(lines))
    return csv_path
