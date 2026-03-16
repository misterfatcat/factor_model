# tests/test_cache_utils.py
import time
from pathlib import Path
import pandas as pd
import pytest
from macro.cache_utils import cache_load_or_fetch


def test_cache_miss_calls_fetch_fn(tmp_path):
    cache_path = tmp_path / "test.parquet"
    df = pd.DataFrame({"value": [1.0, 2.0]})
    calls = []
    def fetch_fn():
        calls.append(1)
        return df
    result = cache_load_or_fetch(cache_path, fetch_fn)
    assert len(calls) == 1
    assert cache_path.exists()
    pd.testing.assert_frame_equal(result, df)


def test_cache_hit_skips_fetch_fn(tmp_path):
    cache_path = tmp_path / "test.parquet"
    df = pd.DataFrame({"value": [3.0]})
    df.to_parquet(cache_path)
    calls = []
    def fetch_fn():
        calls.append(1)
        return df
    result = cache_load_or_fetch(cache_path, fetch_fn)
    assert len(calls) == 0
    pd.testing.assert_frame_equal(result, df)


def test_stale_cache_refetches(tmp_path, mocker):
    cache_path = tmp_path / "stale.parquet"
    old_df = pd.DataFrame({"value": [1.0]})
    old_df.to_parquet(cache_path)
    # Make cache appear 25 hours old
    mocker.patch("macro.cache_utils.time.time", return_value=time.time() + 25 * 3600)
    new_df = pd.DataFrame({"value": [2.0]})
    fetch_fn = mocker.Mock(return_value=new_df)
    result = cache_load_or_fetch(cache_path, fetch_fn)
    fetch_fn.assert_called_once()
    pd.testing.assert_frame_equal(result, new_df)
