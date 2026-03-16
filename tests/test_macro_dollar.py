import numpy as np, pandas as pd
from macro.dollar import compute_dollar_signal

def _df(values):
    dates = pd.bdate_range("2022-01-03", periods=len(values))
    return pd.DataFrame({"value": values}, index=dates)

def test_bearish_rising_dollar(mocker, tmp_path):
    vals = [100.0] * 21 + [103.0]   # +3% over 20 days
    mocker.patch("macro.dollar.cache_load_or_fetch", return_value=_df(vals))
    mocker.patch("macro.dollar.STATE_PATH", tmp_path / "s.json")
    assert compute_dollar_signal()["signal"] == "BEARISH"

def test_bullish_falling_dollar(mocker, tmp_path):
    vals = [100.0] * 21 + [97.0]    # -3%
    mocker.patch("macro.dollar.cache_load_or_fetch", return_value=_df(vals))
    mocker.patch("macro.dollar.STATE_PATH", tmp_path / "s.json")
    assert compute_dollar_signal()["signal"] == "BULLISH"

def test_short_history_returns_neutral(mocker, tmp_path):
    mocker.patch("macro.dollar.cache_load_or_fetch", return_value=_df([100.0] * 5))
    mocker.patch("macro.dollar.STATE_PATH", tmp_path / "s.json")
    assert compute_dollar_signal()["signal"] == "NEUTRAL"
