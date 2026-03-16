"""
test_universe.py
----------------
Tests for data/universe.py :: load_universe()
"""

import pytest
import pandas as pd

from data.universe import load_universe


def test_returns_required_columns(universe_csv):
    df = load_universe(universe_csv)
    required = {"ticker", "company_name", "sector", "exchange", "market_value_usd"}
    assert required <= set(df.columns)


def test_equity_only(universe_csv):
    df = load_universe(universe_csv)
    # The CSV has one Money Market row; it must not appear in output
    # We verify by checking that every row came from an equity row
    # (market value > 0 and a valid ticker is a proxy; direct check = row count)
    assert len(df) == 3  # AAA, BBB, BRKB — not XYZ


def test_ticker_remap_brkb(universe_csv):
    df = load_universe(universe_csv)
    assert "BRK-B" in df["ticker"].values
    assert "BRKB" not in df["ticker"].values


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_universe(tmp_path / "nonexistent.csv")


def test_missing_asset_class_column_raises(tmp_path):
    """CSV that skips the Asset Class column should raise ValueError."""
    csv_path = tmp_path / "bad.csv"
    lines = [""] * 9
    lines.append("Ticker,Name,Market Value,Sector,Exchange")
    lines.append("AAA,Company AAA,5000000000,Technology,NYSE")
    csv_path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Asset Class"):
        load_universe(csv_path)


def test_min_etf_holding_filter(universe_csv):
    """Row with near-zero market value dropped when threshold set."""
    # Add a near-zero row to the CSV
    content = universe_csv.read_text()
    content += "\nZZZ,Tiny Co,Equity,1,Technology,NYSE"
    universe_csv.write_text(content)

    df_no_filter = load_universe(universe_csv, min_etf_holding_m=0.0)
    df_filtered = load_universe(universe_csv, min_etf_holding_m=1.0)  # 1M threshold

    assert "ZZZ" in df_no_filter["ticker"].values
    assert "ZZZ" not in df_filtered["ticker"].values
