# tests/test_macro_yield_curve.py
import json
import pandas as pd
import pytest
from macro.yield_curve import compute_yield_curve_signal, _conviction


def _mock_df(value: float) -> pd.DataFrame:
    return pd.DataFrame({"value": [value]}, index=pd.to_datetime(["2026-03-12"]))


def test_bearish_signal(mocker, tmp_path):
    mocker.patch("macro.yield_curve.cache_load_or_fetch", return_value=_mock_df(-0.5))
    mocker.patch("macro.yield_curve.STATE_PATH", tmp_path / "yield_curve.json")
    result = compute_yield_curve_signal()
    assert result["signal"] == "BEARISH"
    assert result["conviction"] >= 60


def test_bullish_signal(mocker, tmp_path):
    mocker.patch("macro.yield_curve.cache_load_or_fetch", return_value=_mock_df(1.5))
    mocker.patch("macro.yield_curve.STATE_PATH", tmp_path / "yield_curve.json")
    result = compute_yield_curve_signal()
    assert result["signal"] == "BULLISH"
    assert result["conviction"] >= 65


def test_neutral_signal(mocker, tmp_path):
    mocker.patch("macro.yield_curve.cache_load_or_fetch", return_value=_mock_df(0.3))
    mocker.patch("macro.yield_curve.STATE_PATH", tmp_path / "yield_curve.json")
    result = compute_yield_curve_signal()
    assert result["signal"] == "NEUTRAL"
    assert result["conviction"] == 40


def test_writes_json_file(mocker, tmp_path):
    mocker.patch("macro.yield_curve.cache_load_or_fetch", return_value=_mock_df(-0.3))
    state_path = tmp_path / "yield_curve.json"
    mocker.patch("macro.yield_curve.STATE_PATH", state_path)
    compute_yield_curve_signal()
    data = json.loads(state_path.read_text())
    assert {"signal", "conviction", "rationale", "value", "as_of"} <= data.keys()


def test_conviction_scales_with_severity():
    assert _conviction(-1.0) > _conviction(-0.5)
    assert _conviction(2.0) > _conviction(1.0)
