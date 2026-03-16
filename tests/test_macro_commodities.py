import pandas as pd
from macro.commodities import compute_commodities_signal

def _df(copper_vals):
    dates = pd.bdate_range("2022-01-03", periods=len(copper_vals))
    return pd.DataFrame({"HG=F": copper_vals}, index=dates)

def test_bullish_rising_copper(mocker, tmp_path):
    vals = [4.0] * 21 + [4.2]   # +5%
    mocker.patch("macro.commodities.cache_load_or_fetch", return_value=_df(vals))
    mocker.patch("macro.commodities.STATE_PATH", tmp_path / "s.json")
    assert compute_commodities_signal()["signal"] == "BULLISH"

def test_bearish_falling_copper(mocker, tmp_path):
    vals = [4.0] * 21 + [3.8]   # -5%
    mocker.patch("macro.commodities.cache_load_or_fetch", return_value=_df(vals))
    mocker.patch("macro.commodities.STATE_PATH", tmp_path / "s.json")
    assert compute_commodities_signal()["signal"] == "BEARISH"
