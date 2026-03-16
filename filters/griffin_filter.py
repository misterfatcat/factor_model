# filters/griffin_filter.py
"""
griffin_filter.py
-----------------
Ken Griffin residual momentum: stock 3M return minus sector ETF 3M return.
Positive residual = outperforming sector → BUY.
"""
import logging
from pathlib import Path

import yfinance as yf

from macro.cache_utils import cache_load_or_fetch
from sector.sector_rotation import SECTOR_TO_ETF

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent
LOOKBACK = 63   # ~3 months


def _fetch_prices(ticker: str):
    import pandas as pd
    df = yf.download(ticker, period="1y", auto_adjust=True, progress=False)
    return df[["Close"]]


def run_griffin_filter(ticker: str, sector: str, force_refresh: bool = False) -> dict:
    etf = SECTOR_TO_ETF.get(sector)
    if not etf:
        logger.warning("Griffin [%s] no ETF mapped for sector '%s'", ticker, sector)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"No ETF for sector: {sector}"}

    def _fetch(sym):
        cache_path = PROJECT_ROOT / "cache" / "filters" / f"prices_{sym}.parquet"
        if force_refresh and cache_path.exists():
            cache_path.unlink()
        return cache_load_or_fetch(cache_path, lambda: _fetch_prices(sym))

    try:
        stock_df = _fetch(ticker)
        etf_df   = _fetch(etf)
    except Exception as e:
        logger.warning("Griffin [%s] fetch failed: %s", ticker, e)
        return {"ticker": ticker, "verdict": "NO_BUY", "reason": f"Data error: {e}"}

    stock_close = stock_df["Close"].squeeze().dropna()
    etf_close   = etf_df["Close"].squeeze().dropna()

    if len(stock_close) < LOOKBACK + 1 or len(etf_close) < LOOKBACK + 1:
        return {"ticker": ticker, "verdict": "NO_BUY",
                "reason": "Insufficient history for 3M residual momentum"}

    stock_ret = float(stock_close.iloc[-1] / stock_close.iloc[-LOOKBACK - 1] - 1)
    etf_ret   = float(etf_close.iloc[-1]   / etf_close.iloc[-LOOKBACK - 1]   - 1)
    residual  = stock_ret - etf_ret

    if residual > 0:
        return {"ticker": ticker, "verdict": "BUY",
                "reason": f"Residual 3M vs {etf}: {residual:+.2%} (stock {stock_ret:+.2%}, ETF {etf_ret:+.2%})"}
    return {"ticker": ticker, "verdict": "NO_BUY",
            "reason": f"Residual 3M vs {etf}: {residual:+.2%} (stock {stock_ret:+.2%}, ETF {etf_ret:+.2%})"}
