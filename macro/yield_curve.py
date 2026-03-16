# macro/yield_curve.py
"""
yield_curve.py
--------------
FRED T10Y2Y: 10Y - 2Y Treasury yield spread (percentage points).
Negative (inverted) = historically precedes recessions → BEARISH.
Steeply positive = healthy term premium → BULLISH.
"""
import json
import logging
import os
from pathlib import Path

import pandas as pd

from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "macro" / "yield_curve.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "macro_yield_curve.json"

FRED_SERIES = "T10Y2Y"
BEARISH_THRESHOLD = -0.25
BULLISH_THRESHOLD = 0.75


def _fetch_series() -> pd.DataFrame:
    import fredapi
    from dotenv import load_dotenv
    load_dotenv()
    fred = fredapi.Fred(api_key=os.environ["FRED_API_KEY"])
    series = fred.get_series(FRED_SERIES, observation_start="2020-01-01")
    df = series.dropna().to_frame(name="value")
    df.index.name = "date"
    return df


def _conviction(spread: float) -> int:
    if spread < BEARISH_THRESHOLD:
        raw = min(abs(spread - BEARISH_THRESHOLD) / 0.75, 1.0)
        return int(60 + 30 * raw)
    if spread > BULLISH_THRESHOLD:
        raw = min((spread - BULLISH_THRESHOLD) / 1.25, 1.0)
        return int(65 + 20 * raw)
    return 40


def compute_yield_curve_signal() -> dict:
    """Fetch T10Y2Y, compute signal, write to data/state/macro_yield_curve.json."""
    df = cache_load_or_fetch(CACHE_PATH, _fetch_series)
    latest = float(df["value"].iloc[-1])
    as_of = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])

    if latest < BEARISH_THRESHOLD:
        signal, rationale = "BEARISH", f"T10Y2Y at {latest:.2f} ppts — yield curve inverted"
    elif latest > BULLISH_THRESHOLD:
        signal, rationale = "BULLISH", f"T10Y2Y at {latest:.2f} ppts — healthy term premium"
    else:
        signal, rationale = "NEUTRAL", f"T10Y2Y at {latest:.2f} ppts — near flat"

    result = {"signal": signal, "conviction": _conviction(latest),
              "rationale": rationale, "value": round(latest, 4), "as_of": as_of}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Yield curve: %s (conviction=%d, spread=%.2f)", signal, result["conviction"], latest)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_yield_curve_signal(), indent=2))
