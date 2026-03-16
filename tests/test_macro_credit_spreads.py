import pandas as pd
from macro.credit_spreads import compute_credit_spreads_signal, _conviction

def _df(v): return pd.DataFrame({"value": [v]}, index=pd.to_datetime(["2026-03-12"]))

def test_bullish(mocker, tmp_path):
    mocker.patch("macro.credit_spreads.cache_load_or_fetch", return_value=_df(2.8))
    mocker.patch("macro.credit_spreads.STATE_PATH", tmp_path / "s.json")
    assert compute_credit_spreads_signal()["signal"] == "BULLISH"

def test_bearish(mocker, tmp_path):
    mocker.patch("macro.credit_spreads.cache_load_or_fetch", return_value=_df(6.2))
    mocker.patch("macro.credit_spreads.STATE_PATH", tmp_path / "s.json")
    assert compute_credit_spreads_signal()["signal"] == "BEARISH"

def test_neutral(mocker, tmp_path):
    mocker.patch("macro.credit_spreads.cache_load_or_fetch", return_value=_df(4.5))
    mocker.patch("macro.credit_spreads.STATE_PATH", tmp_path / "s.json")
    assert compute_credit_spreads_signal()["signal"] == "NEUTRAL"
