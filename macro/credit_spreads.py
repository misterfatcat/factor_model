"""FRED BAMLH0A0HYM2: HY OAS in percent (3.50=350bps). Below 3.50=BULLISH, above 5.50=BEARISH."""
import json, logging, os
from pathlib import Path
import pandas as pd
from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "macro" / "credit_spreads.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "macro_credit_spreads.json"
FRED_SERIES = "BAMLH0A0HYM2"
BULLISH_THRESHOLD, BEARISH_THRESHOLD = 3.50, 5.50


def _fetch_series():
    import fredapi
    from dotenv import load_dotenv
    load_dotenv()
    fred = fredapi.Fred(api_key=os.environ["FRED_API_KEY"])
    series = fred.get_series(FRED_SERIES, observation_start="2020-01-01")
    df = series.dropna().to_frame(name="value")
    df.index.name = "date"
    return df


def _conviction(oas: float) -> int:
    if oas < BULLISH_THRESHOLD:
        return int(55 + 25 * min((BULLISH_THRESHOLD - oas) / 2.0, 1.0))
    if oas > BEARISH_THRESHOLD:
        return int(65 + 25 * min((oas - BEARISH_THRESHOLD) / 3.0, 1.0))
    return 40


def compute_credit_spreads_signal() -> dict:
    df = cache_load_or_fetch(CACHE_PATH, _fetch_series)
    latest = float(df["value"].iloc[-1])
    as_of = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])
    bps = int(latest * 100)
    if latest < BULLISH_THRESHOLD:
        signal, rationale = "BULLISH", f"HY OAS at {bps}bps — spreads tight, risk appetite strong"
    elif latest > BEARISH_THRESHOLD:
        signal, rationale = "BEARISH", f"HY OAS at {bps}bps — spreads wide, credit stress (Marks: risk-off)"
    else:
        signal, rationale = "NEUTRAL", f"HY OAS at {bps}bps — spreads moderate"
    result = {"signal": signal, "conviction": _conviction(latest),
              "rationale": rationale, "value": round(latest, 4), "as_of": as_of}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Credit spreads: %s (%dbps)", signal, bps)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_credit_spreads_signal(), indent=2))
