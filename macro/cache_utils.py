# macro/cache_utils.py
"""
cache_utils.py
--------------
Shared 24-hour Parquet cache for all macro and sector data fetchers.
"""
import logging
import time
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def cache_load_or_fetch(
    cache_path: Path,
    fetch_fn,
    max_age_hours: int = 24,
) -> pd.DataFrame:
    """
    Return cached DataFrame if fresh; otherwise call fetch_fn(), save, and return.

    Parameters
    ----------
    cache_path : Path
        Where to read/write the Parquet file.
    fetch_fn : callable
        Zero-argument function that returns a pd.DataFrame.
    max_age_hours : int
        Cache TTL in hours. Default 24.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < max_age_hours:
            logger.info("Cache hit: %s (%.1fh old)", cache_path.name, age_hours)
            return pd.read_parquet(cache_path)
        logger.info("Cache stale: %s (%.1fh old, limit %dh)", cache_path.name, age_hours, max_age_hours)
    else:
        logger.info("Cache miss: %s", cache_path.name)

    df = fetch_fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return df
