"""VIX from yfinance ^VIX. Below 15 = BULLISH, above 25 = BEARISH."""
import json, logging
from pathlib import Path
import yfinance as yf
from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "macro" / "volatility.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "macro_volatility.json"
BULLISH_THRESHOLD, BEARISH_THRESHOLD = 15.0, 25.0


def _fetch_series():
    df = yf.download("^VIX", period="1y", auto_adjust=True, progress=False)
    return df[["Close"]].squeeze().rename("value").to_frame()


def _conviction(vix: float) -> int:
    if vix < BULLISH_THRESHOLD:
        return int(55 + 25 * min((BULLISH_THRESHOLD - vix) / 10.0, 1.0))
    if vix > BEARISH_THRESHOLD:
        return int(60 + 30 * min((vix - BEARISH_THRESHOLD) / 20.0, 1.0))
    return 40


def compute_volatility_signal() -> dict:
    df = cache_load_or_fetch(CACHE_PATH, _fetch_series)
    latest = float(df["value"].iloc[-1])
    as_of = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])
    if latest < BULLISH_THRESHOLD:
        signal, rationale = "BULLISH", f"VIX at {latest:.1f} — low fear, risk appetite healthy"
    elif latest > BEARISH_THRESHOLD:
        signal, rationale = "BEARISH", f"VIX at {latest:.1f} — elevated fear, risk-off environment"
    else:
        signal, rationale = "NEUTRAL", f"VIX at {latest:.1f} — moderate fear, neutral conditions"
    result = {"signal": signal, "conviction": _conviction(latest),
              "rationale": rationale, "value": round(latest, 2), "as_of": as_of}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Volatility: %s (VIX=%.1f)", signal, latest)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_volatility_signal(), indent=2))
