# tests/test_sector_rotation.py
import json
import numpy as np
import pandas as pd
import pytest
from sector.sector_rotation import (
    SECTOR_ETFS,
    _compute_rankings,
    compute_sector_rotation,
    get_sector_label,
)


def _make_prices(etfs, n=250, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    data = {etf: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))) for etf in etfs}
    data["SPY"] = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    return pd.DataFrame(data, index=dates)


def test_ranking_produces_11_rows():
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    result = _compute_rankings(prices)
    assert len(result) == 11


def test_ranking_labels_correct():
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    result = _compute_rankings(prices)
    labels = [r["label"] for r in result]
    assert labels.count("OVERWEIGHT") == 3
    assert labels.count("UNDERWEIGHT") == 3
    assert labels.count("NEUTRAL") == 5


def test_ranking_sorted_by_score_desc():
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    result = _compute_rankings(prices)
    scores = [r["score"] for r in result]
    assert scores == sorted(scores, reverse=True)


def test_rank_1_is_overweight():
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    result = _compute_rankings(prices)
    assert result[0]["rank"] == 1
    assert result[0]["label"] == "OVERWEIGHT"


def test_rank_11_is_underweight():
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    result = _compute_rankings(prices)
    assert result[-1]["rank"] == 11
    assert result[-1]["label"] == "UNDERWEIGHT"


def test_writes_json(mocker, tmp_path):
    prices = _make_prices(list(SECTOR_ETFS.keys()))
    mocker.patch("sector.sector_rotation.cache_load_or_fetch", return_value=prices)
    mocker.patch("sector.sector_rotation.STATE_PATH", tmp_path / "sector.json")
    result = compute_sector_rotation()
    assert (tmp_path / "sector.json").exists()
    data = json.loads((tmp_path / "sector.json").read_text())
    assert len(data) == 11


def test_get_sector_label_overweight():
    rotation = [{"sector": "Information Technology", "label": "OVERWEIGHT"}]
    assert get_sector_label("Information Technology", rotation) == "OVERWEIGHT"


def test_get_sector_label_missing_returns_neutral():
    assert get_sector_label("Unknown Sector", []) == "NEUTRAL"
