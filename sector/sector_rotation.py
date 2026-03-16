# sector/sector_rotation.py
"""
sector_rotation.py
------------------
Ranks 11 GICS sector ETFs by 1M and 3M excess return vs SPY.
Top 3 = OVERWEIGHT, bottom 3 = UNDERWEIGHT, rest = NEUTRAL.
"""
import json
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
CACHE_PATH = PROJECT_ROOT / "cache" / "sector" / "sector_etfs.parquet"
STATE_PATH = PROJECT_ROOT / "data" / "state" / "sector_rotation.json"

SECTOR_ETFS = {
    "XLK": "Information Technology",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
    "XLC": "Communication Services",
}

# Map screener sector strings → ETF ticker
# Includes aliases for screener sector names that differ from GICS full names
SECTOR_TO_ETF = {v: k for k, v in SECTOR_ETFS.items()}
SECTOR_TO_ETF["Communication"] = "XLC"   # screener truncates "Communication Services"

LOOKBACK_1M = 21
LOOKBACK_3M = 63


def _fetch_prices() -> pd.DataFrame:
    tickers = list(SECTOR_ETFS.keys()) + ["SPY"]
    df = yf.download(tickers, period="1y", auto_adjust=True, progress=False)["Close"]
    return df


def _compute_rankings(prices: pd.DataFrame) -> list[dict]:
    """Given prices DataFrame with ETF and SPY columns, return list sorted by score desc."""
    spy = prices["SPY"]
    results = []

    for etf, sector in SECTOR_ETFS.items():
        if etf not in prices.columns:
            logger.warning("ETF %s not in prices — skipping", etf)
            continue
        col = prices[etf].dropna()
        if len(col) < LOOKBACK_3M + 1:
            logger.warning("ETF %s has insufficient history (%d rows)", etf, len(col))
            continue

        spy_clean = spy.reindex(col.index).dropna()

        ret_1m = col.iloc[-1] / col.iloc[-LOOKBACK_1M - 1] - 1
        spy_1m = spy_clean.iloc[-1] / spy_clean.iloc[-LOOKBACK_1M - 1] - 1
        excess_1m = ret_1m - spy_1m

        ret_3m = col.iloc[-1] / col.iloc[-LOOKBACK_3M - 1] - 1
        spy_3m = spy_clean.iloc[-1] / spy_clean.iloc[-LOOKBACK_3M - 1] - 1
        excess_3m = ret_3m - spy_3m

        composite = (excess_1m + excess_3m) / 2.0
        results.append({
            "etf": etf,
            "sector": sector,
            "excess_1m": round(float(excess_1m), 4),
            "excess_3m": round(float(excess_3m), 4),
            "score": round(float(composite), 4),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    n = len(results)
    for i, r in enumerate(results):
        r["rank"] = i + 1
        if i < 3:
            r["label"] = "OVERWEIGHT"
        elif i >= n - 3:
            r["label"] = "UNDERWEIGHT"
        else:
            r["label"] = "NEUTRAL"

    return results


def compute_sector_rotation() -> list[dict]:
    """Fetch ETF prices, compute rankings, write to data/state/sector_rotation.json."""
    prices = cache_load_or_fetch(CACHE_PATH, _fetch_prices)
    results = _compute_rankings(prices)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(results, indent=2))
    logger.info("Sector rotation complete. Top 3: %s",
                ", ".join(r["sector"] for r in results[:3]))
    return results


def get_sector_label(sector: str, rotation: list[dict]) -> str:
    """Look up OVERWEIGHT/NEUTRAL/UNDERWEIGHT for a given sector name."""
    for r in rotation:
        if r["sector"] == sector:
            return r["label"]
    return "NEUTRAL"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    results = compute_sector_rotation()
    for r in results:
        print(f"{r['rank']:2d}. {r['etf']} ({r['sector']:<28}) {r['label']:<12} score={r['score']:+.4f}")
