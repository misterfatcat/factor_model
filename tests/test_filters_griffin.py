import pandas as pd
from filters.griffin_filter import run_griffin_filter


def _price_df(values):
    dates = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.DataFrame({"Close": values}, index=dates)


def test_buy_when_stock_outperforms_etf(mocker, tmp_path):
    mocker.patch("filters.griffin_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    # Use a call counter to return different DataFrames for stock vs ETF
    stock_df = _price_df([100.0] * 64 + [120.0])  # +20%
    etf_df   = _price_df([100.0] * 64 + [110.0])  # +10%
    call_count = [0]
    def fake_cache(path, fn, **kw):
        call_count[0] += 1
        return stock_df if call_count[0] == 1 else etf_df
    mocker.patch("filters.griffin_filter.cache_load_or_fetch", side_effect=fake_cache)
    result = run_griffin_filter("AAPL", "Information Technology")
    assert result["verdict"] == "BUY"


def test_no_buy_when_stock_underperforms(mocker, tmp_path):
    mocker.patch("filters.griffin_filter.PROJECT_ROOT", tmp_path)
    (tmp_path / "cache" / "filters").mkdir(parents=True)
    stock_df = _price_df([100.0] * 64 + [105.0])  # +5%
    etf_df   = _price_df([100.0] * 64 + [115.0])  # +15%
    call_count = [0]
    def fake_cache(path, fn, **kw):
        call_count[0] += 1
        return stock_df if call_count[0] == 1 else etf_df
    mocker.patch("filters.griffin_filter.cache_load_or_fetch", side_effect=fake_cache)
    result = run_griffin_filter("AAPL", "Information Technology")
    assert result["verdict"] == "NO_BUY"


def test_no_buy_for_unknown_sector(mocker, tmp_path):
    result = run_griffin_filter("XYZ", "Unknown Sector XYZ")
    assert result["verdict"] == "NO_BUY"
    assert "No ETF" in result["reason"]
