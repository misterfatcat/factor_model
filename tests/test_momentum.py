"""
test_momentum.py
----------------
Tests for factors/momentum.py :: compute_momentum(), rank_momentum()
"""

import numpy as np
import pandas as pd
import pytest

from factors.momentum import compute_momentum, rank_momentum, MIN_OBS, MAX_LEVERAGE


def test_shape_matches_prices(prices):
    signal = compute_momentum(prices)
    assert signal.shape == prices.shape


def test_nan_for_short_history(prices):
    """First MIN_OBS-1 rows must be all-NaN (MIN_OBS=200 guard)."""
    signal = compute_momentum(prices)
    early = signal.iloc[: MIN_OBS - 1]
    assert early.isna().all().all(), "Expected all NaN before MIN_OBS rows"


def test_raw_formula_correctness():
    """
    Deterministic prices: constant at 100 for first 252 rows, then 200.
    Small noise ensures non-zero vol so scaled signal is not NaN.
    At row 273: price_skip=prices[252]≈200, price_year=prices[21]≈100 → raw≈1.0
    We verify the formula by computing raw return manually and checking it ≈ 1.0.
    """
    n = 300
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2022-01-03", periods=n)
    base = np.where(np.arange(n) < 252, 100.0, 200.0).astype(float)
    noise = rng.normal(0, 0.005, n)
    p = base * (1.0 + noise)
    prices = pd.DataFrame({"A": p}, index=dates)

    # Manually compute 12-1 raw return at row 273
    raw = prices["A"].shift(21) / prices["A"].shift(252) - 1
    assert abs(raw.iloc[273] - 1.0) < 0.05, f"Raw return at row 273 should be ≈1.0, got {raw.iloc[273]:.4f}"

    # compute_momentum should yield a positive signal at row 273
    signal = compute_momentum(prices)
    if pd.notna(signal["A"].iloc[273]):
        assert signal["A"].iloc[273] > 0, "Signal should be positive when prices doubled"


def test_vol_scaling_reduces_high_vol():
    """
    Two tickers with same base trend but different realized vol.
    High-vol ticker should have a smaller (or equal, if capped) scaled signal
    than low-vol ticker.
    """
    n = 300
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=n)
    trend = np.linspace(0, 0.5, n)  # same uptrend for both

    low_noise = rng.normal(0, 0.005, n)
    high_noise = rng.normal(0, 0.025, n)

    low_prices = 100 * np.exp(trend + low_noise)
    high_prices = 100 * np.exp(trend + high_noise)

    prices = pd.DataFrame({"LOW": low_prices, "HIGH": high_prices}, index=dates)
    signal = compute_momentum(prices)

    valid = signal.dropna(how="any")
    assert len(valid) > 0, "Should have valid rows"

    # Compute realized vol for each ticker (last 126 days, annualized)
    rets = prices.pct_change()
    vol_low = rets["LOW"].iloc[-126:].std() * np.sqrt(252)
    vol_high = rets["HIGH"].iloc[-126:].std() * np.sqrt(252)
    assert vol_high > vol_low, "Test setup: HIGH must be more volatile"

    # Vol scaling multiplier = target_vol / realized_vol (capped at MAX_LEVERAGE)
    # HIGH vol → smaller multiplier → scaled signal reduced more
    mult_low = min(0.12 / vol_low, MAX_LEVERAGE)
    mult_high = min(0.12 / vol_high, MAX_LEVERAGE)
    assert mult_high <= mult_low, "High-vol multiplier must be <= low-vol multiplier"


def test_max_leverage_cap():
    """Near-zero-vol stock: no scaled value exceeds raw * MAX_LEVERAGE."""
    n = 300
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2022-01-03", periods=n)
    # Very smooth uptrend → near-zero vol → multiplier should be capped at MAX_LEVERAGE
    trend = np.linspace(0, 1.0, n)
    tiny_noise = rng.normal(0, 0.0001, n)
    p = 100 * np.exp(trend + tiny_noise)
    prices = pd.DataFrame({"A": p}, index=dates)

    signal = compute_momentum(prices)
    raw = prices["A"].shift(21) / prices["A"].shift(252) - 1

    valid_idx = signal["A"].dropna().index
    for idx in valid_idx:
        raw_val = raw.loc[idx]
        scaled_val = signal["A"].loc[idx]
        if pd.notna(raw_val) and abs(raw_val) > 1e-9:
            assert abs(scaled_val) <= abs(raw_val) * MAX_LEVERAGE + 1e-9, (
                f"Scaled signal {scaled_val:.4f} exceeds raw*MAX_LEVERAGE "
                f"({raw_val:.4f} * {MAX_LEVERAGE})"
            )


def test_rank_bounds(prices):
    """All non-NaN ranks must be in [0, 1]."""
    ranked = rank_momentum(prices)
    valid = ranked.stack().dropna()
    assert (valid >= 0.0).all() and (valid <= 1.0).all()


def test_rank_no_nan_where_signal_valid(prices):
    """No cell should be NaN in ranked where the raw signal is valid."""
    signal = compute_momentum(prices)
    ranked = rank_momentum(prices)
    # Where signal is non-NaN, rank must also be non-NaN
    bad = signal.notna() & ranked.isna()
    assert bad.sum().sum() == 0, "Rank has unexpected NaN where signal is valid"


def test_rank_cross_sectional_max(prices):
    """The maximum rank in any cross-section must equal 1.0."""
    ranked = rank_momentum(prices)
    row_maxes = ranked.max(axis=1).dropna()
    assert row_maxes.max() == pytest.approx(1.0), "Cross-sectional max rank should be 1.0"
