import json, pandas as pd
from macro.volatility import compute_volatility_signal, _conviction

def _df(v): return pd.DataFrame({"value": [v]}, index=pd.to_datetime(["2026-03-12"]))

def test_bullish(mocker, tmp_path):
    mocker.patch("macro.volatility.cache_load_or_fetch", return_value=_df(12.0))
    mocker.patch("macro.volatility.STATE_PATH", tmp_path / "s.json")
    r = compute_volatility_signal(); assert r["signal"] == "BULLISH"

def test_bearish(mocker, tmp_path):
    mocker.patch("macro.volatility.cache_load_or_fetch", return_value=_df(32.0))
    mocker.patch("macro.volatility.STATE_PATH", tmp_path / "s.json")
    r = compute_volatility_signal(); assert r["signal"] == "BEARISH"

def test_neutral(mocker, tmp_path):
    mocker.patch("macro.volatility.cache_load_or_fetch", return_value=_df(20.0))
    mocker.patch("macro.volatility.STATE_PATH", tmp_path / "s.json")
    r = compute_volatility_signal(); assert r["signal"] == "NEUTRAL"

def test_conviction_scales(mocker, tmp_path):
    assert _conviction(10.0) > _conviction(14.0)   # lower VIX = more bullish conviction
    assert _conviction(40.0) > _conviction(27.0)   # higher VIX = more bearish conviction
