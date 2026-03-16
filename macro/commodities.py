"""Copper (HG=F) 20-day momentum as growth signal. Rising >+2% = BULLISH. Falling <-2% = BEARISH."""
import json, logging
from pathlib import Path
import pandas as pd
import yfinance as yf
from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "macro" / "commodities.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "macro_commodities.json"
BULLISH_THRESHOLD, BEARISH_THRESHOLD = 0.02, -0.02
LOOKBACK = 20


def _fetch_series():
    dfs = {}
    for sym in ["HG=F", "GC=F", "CL=F"]:
        df = yf.download(sym, period="1y", auto_adjust=True, progress=False)
        if not df.empty:
            close = df["Close"]
            # yfinance >=0.2.x returns MultiIndex columns for single-ticker downloads;
            # squeeze DataFrame to Series so pd.DataFrame(dfs) works correctly.
            if isinstance(close, pd.DataFrame):
                close = close.squeeze()
            dfs[sym] = close
    if not dfs:
        return pd.DataFrame(columns=["HG=F"])
    return pd.DataFrame(dfs)


def _conviction(change: float) -> int:
    if change > BULLISH_THRESHOLD:
        return int(55 + 25 * min((change - BULLISH_THRESHOLD) / 0.06, 1.0))
    if change < BEARISH_THRESHOLD:
        return int(55 + 25 * min(abs(change - BEARISH_THRESHOLD) / 0.06, 1.0))
    return 35


def compute_commodities_signal() -> dict:
    df = cache_load_or_fetch(CACHE_PATH, _fetch_series)
    if "HG=F" not in df.columns or len(df) < LOOKBACK + 1:
        return {"signal": "NEUTRAL", "conviction": 30,
                "rationale": "Insufficient copper data", "value": None, "as_of": "N/A"}
    copper = df["HG=F"].dropna()
    change = float((copper.iloc[-1] - copper.iloc[-LOOKBACK - 1]) / copper.iloc[-LOOKBACK - 1])
    as_of = str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1])
    pct = change * 100
    context_parts = []
    for sym, label in [("GC=F", "gold"), ("CL=F", "oil")]:
        if sym in df.columns:
            col = df[sym].dropna()
            if len(col) >= LOOKBACK + 1:
                chg = (col.iloc[-1] - col.iloc[-LOOKBACK - 1]) / col.iloc[-LOOKBACK - 1] * 100
                context_parts.append(f"{label} {chg:+.1f}%")
    context = f" ({', '.join(context_parts)})" if context_parts else ""
    if change > BULLISH_THRESHOLD:
        signal, rationale = "BULLISH", f"Copper {pct:+.1f}% over 20d — growth signal{context}"
    elif change < BEARISH_THRESHOLD:
        signal, rationale = "BEARISH", f"Copper {pct:+.1f}% over 20d — demand weakness{context}"
    else:
        signal, rationale = "NEUTRAL", f"Copper {pct:+.1f}% over 20d — range-bound{context}"
    result = {"signal": signal, "conviction": _conviction(change),
              "rationale": rationale, "value": round(change, 4), "as_of": as_of}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(result, indent=2))
    logger.info("Commodities: %s (copper 20d=%.1f%%)", signal, pct)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print(json.dumps(compute_commodities_signal(), indent=2))
