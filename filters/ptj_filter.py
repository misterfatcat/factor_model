# filters/ptj_filter.py
"""
ptj_filter.py
-------------
Paul Tudor Jones 200-day SMA rule.
BUY if current close > 200-day SMA. NO_BUY otherwise.
"""
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from macro.cache_utils import cache_load_or_fetch

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
SMA_PERIOD = 200


def _fetch_prices(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
    return df[["Close"]]


def run_ptj_filter(ticker: str, force_refresh: bool = False) -> dict:
    """
    Returns {"ticker": str, "verdict": "BUY"|"NO_BUY", "reason": str}.
    Missing/insufficient data → NO_BUY with warning logged.
    """
    cache_path = PROJECT_ROOT / "cache" / "filters" / f"prices_{ticker}.parquet"
    if force_refresh and cache_path.exists():
        cache_path.unlink()
    try:
        df = cache_load_or_fetch(cache_path, lambda: _fetch_prices(ticker))
    except Exception as e:
        logger.warning("PTJ [%s] price fetch failed: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"Data error: {e}"}

    closes = df["Close"].squeeze().dropna()
    if len(closes) < SMA_PERIOD:
        logger.warning("PTJ [%s] insufficient history (%d < %d)", ticker, len(closes), SMA_PERIOD)
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": f"Insufficient history ({len(closes)} rows)"}

    current = float(closes.iloc[-1])
    sma_200 = float(closes.iloc[-SMA_PERIOD:].mean())

    if current > sma_200:
        return {"ticker": ticker, "verdict": "BUY",
                "reason": f"Close {current:.2f} > 200-SMA {sma_200:.2f}"}
    return {"ticker": ticker, "verdict": "NO_BUY",
            "reason": f"Close {current:.2f} < 200-SMA {sma_200:.2f}"}
