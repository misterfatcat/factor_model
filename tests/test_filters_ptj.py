import numpy as np
import pandas as pd
import pytest
from filters.ptj_filter import run_ptj_filter


def _price_df(values):
    dates = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.DataFrame({"Close": values}, index=dates)


def test_buy_when_above_sma(mocker, tmp_path):
    mocker.patch("filters.ptj_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    vals = list(range(1, 202))   # 1..201; last=201, SMA≈101
    mocker.patch("filters.ptj_filter.cache_load_or_fetch", return_value=_price_df(vals))
    result = run_ptj_filter("AAPL")
    assert result["verdict"] == "BUY"


def test_no_buy_when_below_sma(mocker, tmp_path):
    mocker.patch("filters.ptj_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    vals = list(range(201, 1, -1))   # 201..2; last=2, SMA≈101
    mocker.patch("filters.ptj_filter.cache_load_or_fetch", return_value=_price_df(vals))
    result = run_ptj_filter("AAPL")
    assert result["verdict"] == "NO_BUY"


def test_insufficient_history_returns_no_buy(mocker, tmp_path):
    mocker.patch("filters.ptj_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    mocker.patch("filters.ptj_filter.cache_load_or_fetch", return_value=_price_df([100.0] * 50))
    result = run_ptj_filter("XYZ")
    assert result["verdict"] == "NO_BUY"
    assert "Insufficient" in result["reason"]


def test_data_error_returns_no_buy(mocker, tmp_path):
    mocker.patch("filters.ptj_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    mocker.patch("filters.ptj_filter.cache_load_or_fetch", side_effect=RuntimeError("timeout"))
    result = run_ptj_filter("FAIL")
    assert result["verdict"] == "NO_BUY"
