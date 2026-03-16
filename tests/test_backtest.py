"""
test_backtest.py
----------------
Tests for backtest/portfolio_backtest.py :: build_top_quintile_mask(), build_top_n_mask()
"""

import numpy as np
import pandas as pd
import pytest

from backtest.portfolio_backtest import (
    build_top_quintile_mask, build_top_n_mask,
    TOP_QUINTILE, TOP_N_HOLDINGS,
)


@pytest.fixture
def quintile_df(prices):
    """Synthetic quintile DataFrame (1-5) matching the prices index/columns."""
    rng = np.random.default_rng(55)
    data = rng.integers(1, 6, size=prices.shape)
    return pd.DataFrame(data, index=prices.index, columns=prices.columns)


def test_mask_correct_values(quintile_df):
    """Mask is True only where quintile == TOP_QUINTILE (5), after shift(1)."""
    mask = build_top_quintile_mask(quintile_df, shift=1)
    # Drop first row (always False after shift) and verify
    for date, row in mask.iloc[1:].iterrows():
        prev_date = quintile_df.index[quintile_df.index.get_loc(date) - 1]
        expected = quintile_df.loc[prev_date] == TOP_QUINTILE
        pd.testing.assert_series_equal(
            row.rename(None), expected.rename(None), check_names=False
        )


def test_mask_shift_by_one(quintile_df):
    """Row 0 must be all False (NaN filled after shift)."""
    mask = build_top_quintile_mask(quintile_df, shift=1)
    assert mask.iloc[0].eq(False).all()


def test_mask_no_nan(quintile_df):
    """Mask must have no NaN values."""
    mask = build_top_quintile_mask(quintile_df, shift=1)
    assert mask.isna().sum().sum() == 0


def test_mask_shift_zero(quintile_df):
    """shift=0 → row 1 equals quintile_df.iloc[1] == TOP_QUINTILE."""
    mask = build_top_quintile_mask(quintile_df, shift=0)
    expected = quintile_df.iloc[1] == TOP_QUINTILE
    pd.testing.assert_series_equal(
        mask.iloc[1].rename(None), expected.rename(None), check_names=False
    )


# ---------------------------------------------------------------------------
# build_top_n_mask tests
# ---------------------------------------------------------------------------

@pytest.fixture
def composite_score_df(prices):
    """Synthetic composite scores (0-1) matching prices shape."""
    rng = np.random.default_rng(77)
    data = rng.random(prices.shape)
    return pd.DataFrame(data, index=prices.index, columns=prices.columns)


def test_top_n_mask_selects_n_stocks(composite_score_df):
    """After shift, each row (except row 0) should have exactly n True values."""
    n = 3
    mask = build_top_n_mask(composite_score_df, n=n, shift=1)
    # Skip row 0 (all False after shift)
    counts = mask.iloc[1:].sum(axis=1)
    assert (counts == n).all(), f"Expected {n} True per row, got:\n{counts.value_counts()}"


def test_top_n_mask_row_zero_all_false(composite_score_df):
    """Row 0 must be all False after shift(1)."""
    mask = build_top_n_mask(composite_score_df, n=3, shift=1)
    assert mask.iloc[0].eq(False).all()


def test_top_n_mask_no_nan(composite_score_df):
    """Mask must have no NaN values."""
    mask = build_top_n_mask(composite_score_df, n=3, shift=1)
    assert mask.isna().sum().sum() == 0


def test_top_n_mask_selects_highest_scores(composite_score_df):
    """The n selected stocks on each date should have the highest scores."""
    n = 2
    mask = build_top_n_mask(composite_score_df, n=n, shift=0)  # no shift for direct check
    for date, row in mask.iterrows():
        selected = composite_score_df.loc[date, row]
        not_selected = composite_score_df.loc[date, ~row]
        if not_selected.empty:
            continue
        assert selected.min() >= not_selected.max() - 1e-10


def test_portfolio_backtest_uses_simfin():
    """Assert that portfolio_backtest.py calls get_fundamentals with source='simfin'."""
    import ast
    from pathlib import Path
    src = (Path(__file__).parent.parent / "backtest" / "portfolio_backtest.py").read_text()
    tree = ast.parse(src)
    calls_found = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get_fundamentals"
        and any(
            kw.arg == "source"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "simfin"
            for kw in node.keywords
        )
    ]
    assert len(calls_found) >= 1, "portfolio_backtest.py must call get_fundamentals(source='simfin')"


def test_factor_eval_uses_simfin():
    """Assert that factor_eval.py calls get_fundamentals with source='simfin'."""
    import ast
    from pathlib import Path
    src = (Path(__file__).parent.parent / "backtest" / "factor_eval.py").read_text()
    tree = ast.parse(src)
    calls_found = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get_fundamentals"
        and any(
            kw.arg == "source"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "simfin"
            for kw in node.keywords
        )
    ]
    assert len(calls_found) >= 1, "factor_eval.py must call get_fundamentals(source='simfin')"
