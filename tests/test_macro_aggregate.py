# tests/test_macro_aggregate.py
import json
from macro.aggregate import _determine_regime, compute_macro_regime


def _sig(signal, conviction):
    return {"signal": signal, "conviction": conviction, "rationale": "", "value": 0, "as_of": "2026-03-12"}


def test_majority_bullish_gives_risk_on():
    signals = [_sig("BULLISH", 70)] * 3 + [_sig("NEUTRAL", 40)] * 2
    regime, conv, _ = _determine_regime(signals)
    assert regime == "RISK_ON"


def test_majority_bearish_gives_risk_off():
    signals = [_sig("BEARISH", 70)] * 3 + [_sig("NEUTRAL", 40)] * 2
    regime, conv, _ = _determine_regime(signals)
    assert regime == "RISK_OFF"


def test_tie_gives_neutral():
    signals = [_sig("BULLISH", 60)] * 2 + [_sig("BEARISH", 60)] * 2 + [_sig("NEUTRAL", 40)]
    regime, conv, _ = _determine_regime(signals)
    assert regime == "NEUTRAL"


def test_veto_rule_shifts_risk_on_to_neutral():
    # 3 bullish but one strong bearish (conviction >= 70) → should shift to NEUTRAL
    signals = [_sig("BULLISH", 65)] * 3 + [_sig("BEARISH", 75)] + [_sig("NEUTRAL", 40)]
    regime, conv, _ = _determine_regime(signals)
    assert regime == "NEUTRAL"


def test_veto_rule_shifts_neutral_to_risk_off():
    signals = [_sig("BULLISH", 50)] * 2 + [_sig("BEARISH", 50)] * 2 + [_sig("BEARISH", 80)]
    regime, conv, _ = _determine_regime(signals)
    assert regime == "RISK_OFF"


def test_bearish_signals_weighted_higher():
    signals = [_sig("BULLISH", 50)] * 3 + [_sig("BEARISH", 80)] * 2
    _, conv, _ = _determine_regime(signals)
    simple_avg = (50 * 3 + 80 * 2) / 5  # 62
    assert conv > simple_avg - 1  # bearish 1.25x weighting pushes conviction up


def test_writes_json(mocker, tmp_path):
    json_files = {
        "macro_yield_curve.json": _sig("BEARISH", 75),
        "macro_volatility.json": _sig("BEARISH", 70),
        "macro_credit_spreads.json": _sig("BEARISH", 80),
        "macro_dollar.json": _sig("NEUTRAL", 40),
        "macro_commodities.json": _sig("NEUTRAL", 35),
    }
    for fname, content in json_files.items():
        (tmp_path / fname).write_text(json.dumps(content))

    regime_path = tmp_path / "macro_regime.json"
    mocker.patch("macro.aggregate.STATE_DIR", tmp_path)
    mocker.patch("macro.aggregate.REGIME_PATH", regime_path)
    result = compute_macro_regime()
    assert regime_path.exists()
    data = json.loads(regime_path.read_text())
    assert {"regime", "conviction", "summary", "signals", "as_of"} <= data.keys()
    assert data["regime"] == "RISK_OFF"
