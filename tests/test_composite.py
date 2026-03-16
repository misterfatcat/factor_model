"""
test_composite.py
-----------------
Tests for factors/composite.py :: compute_composite(), assign_quintiles(),
latest_summary()
"""

import logging

import numpy as np
import pandas as pd
import pytest

from factors.composite import (
    compute_composite, assign_quintiles, latest_summary,
    MOMENTUM_WEIGHT, QUALITY_WEIGHT, MIN_QUALITY_SCORE,
)


@pytest.fixture
def rank_pair(prices):
    """Two random rank DataFrames (0-1) matching the prices shape."""
    rng = np.random.default_rng(99)
    mom = pd.DataFrame(
        rng.random(prices.shape), index=prices.index, columns=prices.columns
    )
    qual = pd.DataFrame(
        rng.random(prices.shape), index=prices.index, columns=prices.columns
    )
    return mom, qual


def test_both_valid_averages(rank_pair):
    """mom=0.8, qual=0.4 → composite = 0.65*0.8 + 0.35*0.4 = 0.66."""
    mom, qual = rank_pair
    mom.iloc[0, 0] = 0.8
    qual.iloc[0, 0] = 0.4
    composite = compute_composite(mom, qual)
    expected = MOMENTUM_WEIGHT * 0.8 + QUALITY_WEIGHT * 0.4
    assert composite.iloc[0, 0] == pytest.approx(expected)


def test_quality_below_threshold_gives_nan(rank_pair):
    """quality < MIN_QUALITY_SCORE (0.2) when both valid → composite NaN."""
    mom, qual = rank_pair
    mom.iloc[0, 0] = 0.8
    qual.iloc[0, 0] = MIN_QUALITY_SCORE - 0.01   # just below threshold
    composite = compute_composite(mom, qual)
    assert pd.isna(composite.iloc[0, 0])


def test_quality_at_threshold_passes(rank_pair):
    """quality == MIN_QUALITY_SCORE exactly → composite is a valid number."""
    mom, qual = rank_pair
    mom.iloc[0, 0] = 0.7
    qual.iloc[0, 0] = MIN_QUALITY_SCORE           # right at threshold
    composite = compute_composite(mom, qual)
    assert not pd.isna(composite.iloc[0, 0])
    assert composite.iloc[0, 0] == pytest.approx(
        MOMENTUM_WEIGHT * 0.7 + QUALITY_WEIGHT * MIN_QUALITY_SCORE
    )


def test_momentum_zero_passes_threshold(rank_pair):
    """momentum == 0.0 (= threshold) still yields a valid composite."""
    mom, qual = rank_pair
    mom.iloc[0, 0] = 0.0
    qual.iloc[0, 0] = 0.5
    composite = compute_composite(mom, qual)
    assert not pd.isna(composite.iloc[0, 0])
    assert composite.iloc[0, 0] == pytest.approx(MOMENTUM_WEIGHT * 0.0 + QUALITY_WEIGHT * 0.5)


def test_one_nan_uses_other(rank_pair):
    """qual NaN → composite equals mom for that cell."""
    mom, qual = rank_pair
    mom.iloc[5, 2] = 0.75
    qual.iloc[5, 2] = float("nan")
    composite = compute_composite(mom, qual)
    assert composite.iloc[5, 2] == pytest.approx(0.75)


def test_both_nan_stays_nan(rank_pair):
    """Both NaN → composite NaN."""
    mom, qual = rank_pair
    mom.iloc[10, 3] = float("nan")
    qual.iloc[10, 3] = float("nan")
    composite = compute_composite(mom, qual)
    assert pd.isna(composite.iloc[10, 3])


def test_bounds(rank_pair):
    """All non-NaN composites must be in [0, 1]."""
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    valid = composite.stack().dropna()
    assert (valid >= 0.0).all() and (valid <= 1.0).all()


def test_quintile_labels_in_range(rank_pair, universe_df):
    """All non-NaN quintile labels must be in {1, 2, 3, 4, 5}."""
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    quintiles = assign_quintiles(composite, universe_df)
    valid_labels = quintiles.stack().dropna()
    assert valid_labels.isin([1, 2, 3, 4, 5]).all()


def test_quintile_nyse_fallback(rank_pair, universe_df, caplog):
    """
    4 NYSE stocks < 50 threshold → warning logged, labels still valid 1–5.
    """
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    with caplog.at_level(logging.WARNING, logger="factors.composite"):
        quintiles = assign_quintiles(composite, universe_df)
    assert any("Falling back" in r.message for r in caplog.records)
    valid = quintiles.stack().dropna()
    assert valid.isin([1, 2, 3, 4, 5]).all()


def test_quintile_nan_preserved(rank_pair, universe_df):
    """NaN composite → NaN quintile."""
    mom, qual = rank_pair
    mom.iloc[:, 0] = float("nan")
    qual.iloc[:, 0] = float("nan")
    composite = compute_composite(mom, qual)
    quintiles = assign_quintiles(composite, universe_df)
    assert quintiles.iloc[:, 0].isna().all()


def test_top_quintile_highest_scores(rank_pair, universe_df):
    """Mean composite score in Q5 must exceed mean in Q1."""
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    quintiles = assign_quintiles(composite, universe_df)

    # Use the latest date where we have quintile data
    valid_dates = quintiles.dropna(how="all").index
    if len(valid_dates) == 0:
        pytest.skip("No valid quintile dates")
    date = valid_dates[-1]

    q5_scores = composite.loc[date, quintiles.loc[date] == 5].dropna()
    q1_scores = composite.loc[date, quintiles.loc[date] == 1].dropna()

    if len(q5_scores) == 0 or len(q1_scores) == 0:
        pytest.skip("Not enough data for Q1/Q5 comparison")

    assert q5_scores.mean() > q1_scores.mean()


def test_latest_summary_columns(rank_pair, universe_df):
    """latest_summary must return all required spec columns."""
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom, qual, quintiles, universe_df)

    required = {
        "ticker", "company_name", "sector", "exchange",
        "momentum_score", "quality_score", "composite_score",
        "momentum_rank", "quality_rank", "composite_rank",
        "quintile", "market_value_usd",
    }
    assert required <= set(summary.columns)


def test_latest_summary_sorted(rank_pair, universe_df):
    """latest_summary must be sorted by composite_score descending."""
    mom, qual = rank_pair
    composite = compute_composite(mom, qual)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom, qual, quintiles, universe_df)
    scores = summary["composite_score"].dropna()
    assert scores.is_monotonic_decreasing
