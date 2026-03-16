"""
aggregate.py
------------
Reads all five macro signal JSONs, applies majority-vote + veto logic,
and writes a single regime signal to data/state/macro_regime.json.
"""
import json
import logging
from pathlib import Path
from datetime import date

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
STATE_DIR = PROJECT_ROOT / "data" / "state"
REGIME_PATH = STATE_DIR / "macro_regime.json"

MODULE_FILES = [
    "macro_yield_curve.json",
    "macro_volatility.json",
    "macro_credit_spreads.json",
    "macro_dollar.json",
    "macro_commodities.json",
]


def _determine_regime(signals: list[dict]) -> tuple[str, int, str]:
    """
    Apply majority-vote + veto rule to a list of signal dicts.
    Returns (regime, conviction, summary_text).
    """
    counts = {"BULLISH": 0, "BEARISH": 0, "NEUTRAL": 0}
    weighted_sum = 0.0
    total_weight = 0.0

    for s in signals:
        sig = s["signal"]
        conv = s["conviction"]
        weight = 1.25 if sig == "BEARISH" else 1.0
        counts[sig] += 1
        weighted_sum += conv * weight
        total_weight += weight

    # Base regime: majority vote
    if counts["BULLISH"] > counts["BEARISH"]:
        regime = "RISK_ON"
    elif counts["BEARISH"] > counts["BULLISH"]:
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"

    # Veto rule: any BEARISH with conviction >= 70 shifts one step toward RISK_OFF
    has_strong_bearish = any(
        s["signal"] == "BEARISH" and s["conviction"] >= 70 for s in signals
    )
    if has_strong_bearish:
        if regime == "RISK_ON":
            regime = "NEUTRAL"
        elif regime == "NEUTRAL":
            regime = "RISK_OFF"

    avg_conviction = int(weighted_sum / total_weight) if total_weight > 0 else 50

    bearish_signals = [s for s in signals if s["signal"] == "BEARISH"]
    summary_parts = [s["rationale"] for s in bearish_signals[:2]]
    if not summary_parts:
        bullish = [s for s in signals if s["signal"] == "BULLISH"]
        summary_parts = [s["rationale"] for s in bullish[:2]]
    summary = "; ".join(summary_parts) + f": {regime}"

    return regime, avg_conviction, summary


def compute_macro_regime() -> dict:
    """Load all five signal JSONs, compute regime, write macro_regime.json."""
    signals = {}
    for fname in MODULE_FILES:
        path = STATE_DIR / fname
        if not path.exists():
            logger.warning("Missing signal file: %s — run the module first", fname)
            continue
        signals[fname] = json.loads(path.read_text())

    if not signals:
        raise FileNotFoundError(
            "No macro signal files found in data/state/. Run macro modules first."
        )

    signal_list = list(signals.values())
    regime, conviction, summary = _determine_regime(signal_list)

    result = {
        "regime": regime,
        "conviction": conviction,
        "summary": summary,
        "signals": {k.replace("macro_", "").replace(".json", ""): v for k, v in signals.items()},
        "as_of": str(date.today()),
    }
    REGIME_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGIME_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Macro regime: %s (conviction=%d)", regime, conviction)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_macro_regime(), indent=2))
