"""DXY (DX=F ICE futures) 20-day momentum. Rising dollar (>+1%) = BEARISH. Falling (<-1%) = BULLISH."""
import json, logging
from pathlib import Path
import pandas as pd
import yfinance as yf
from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "macro" / "dollar.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "macro_dollar.json"
BULLISH_THRESHOLD, BEARISH_THRESHOLD = -0.01, 0.01
LOOKBACK = 20


def _fetch_series():
    # DX-Y.NYB is unreliable on Yahoo Finance; DX=F (ICE DXY front-month futures) is equivalent.
    df = yf.download("DX=F", period="1y", auto_adjust=True, progress=False)
    # yfinance >=0.2.x returns MultiIndex columns; flatten before renaming.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Close"]].rename(columns={"Close": "value"})


def _conviction(change: float) -> int:
    if change < BULLISH_THRESHOLD:
        return int(55 + 25 * min(abs(change - BULLISH_THRESHOLD) / 0.04, 1.0))
    if change > BEARISH_THRESHOLD:
        return int(55 + 25 * min((change - BEARISH_THRESHOLD) / 0.04, 1.0))
    return 35


def compute_dollar_signal() -> dict:
    df = cache_load_or_fetch(CACHE_PATH, _fetch_series)
    if len(df) < LOOKBACK + 1:
        return {"signal": "NEUTRAL", "conviction": 30,
                "rationale": "Insufficient DXY history", "value": None, "as_of": "N/A"}
    current = float(df["value"].iloc[-1])
    prior = float(df["value"].iloc[-LOOKBACK - 1])
    change = (current - prior) / prior
    as_of = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])
    pct = change * 100
    if change < BULLISH_THRESHOLD:
        signal, rationale = "BULLISH", f"DXY {pct:+.1f}% over 20d — falling dollar, equity tailwind"
    elif change > BEARISH_THRESHOLD:
        signal, rationale = "BEARISH", f"DXY {pct:+.1f}% over 20d — rising dollar, equity headwind"
    else:
        signal, rationale = "NEUTRAL", f"DXY {pct:+.1f}% over 20d — dollar range-bound"
    result = {"signal": signal, "conviction": _conviction(change),
              "rationale": rationale, "value": round(change, 4), "as_of": as_of}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Dollar: %s (20d chg=%.1f%%)", signal, pct)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_dollar_signal(), indent=2))
