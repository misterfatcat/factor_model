# tests/test_run_all.py
import pandas as pd
import pytest
from pathlib import Path
from pipeline.run_all import (
    _find_latest_screener,
    _build_action_label,
    _signal_count,
)


def _make_screener_file(tmp_path, n=10):
    tickers = [f"T{i:02d}" for i in range(n)]
    df = pd.DataFrame({
        "Ticker": tickers,
        "Company Name": [f"Co {t}" for t in tickers],
        "Sector": ["Information Technology"] * n,
        "Composite Score": [0.9 - i * 0.05 for i in range(n)],
    })
    path = tmp_path / "russell1000_screen_20260312.xlsx"
    with pd.ExcelWriter(str(path), engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Top 100", index=False)
        df.to_excel(w, sheet_name="All Stocks", index=False)
    return path


def test_find_latest_screener(tmp_path):
    p1 = tmp_path / "russell1000_screen_20260101.xlsx"
    p2 = tmp_path / "russell1000_screen_20260312.xlsx"
    p1.write_bytes(b"x")
    p2.write_bytes(b"x")
    result = _find_latest_screener(tmp_path)
    assert result == p2


def test_find_latest_screener_raises_if_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        _find_latest_screener(tmp_path)


def test_signal_count():
    row = {"PTJ": "✅", "Griffin": "✅", "Marks": "❌", "Ackman": "✅"}
    assert _signal_count(row) == 3


def test_build_action_label():
    assert _build_action_label(4) == "Strong Buy"
    assert _build_action_label(3) == "Buy"
    assert _build_action_label(2) == "Hold"
    assert _build_action_label(1) == "Avoid"
    assert _build_action_label(0) == "Avoid"
