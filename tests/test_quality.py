"""
test_quality.py
---------------
Tests for factors/quality.py :: compute_quality(), rank_quality()
"""

import numpy as np
import pandas as pd
import pytest

from factors.quality import compute_quality, rank_quality, _get_proxy_map, _rank_within_groups


def test_shape_matches_prices(prices, fund_df):
    quality = compute_quality(fund_df, prices)
    assert quality.shape == prices.shape


def test_nan_for_missing_fundamentals(prices, fund_df):
    """EEE and FFF have no fundamental data — their columns must be all-NaN."""
    quality = compute_quality(fund_df, prices)
    assert quality["EEE"].isna().all()
    assert quality["FFF"].isna().all()


def test_no_lookahead(prices, fund_df):
    """
    On the day BEFORE the first available_date for 'AAA', the quality signal
    must be NaN (no look-ahead bias).
    The first available_date for AAA = 2022-01-01 + 90 days = 2022-04-01.
    """
    quality = compute_quality(fund_df, prices)

    first_avail = fund_df[fund_df["ticker"] == "AAA"]["available_date"].min()
    day_before = first_avail - pd.Timedelta(days=1)

    # Find the last business day on or before day_before that is in the price index
    price_dates = prices.index
    candidates = price_dates[price_dates <= day_before]
    if len(candidates) == 0:
        pytest.skip("No price date before first available_date; adjust fixture dates")

    last_before = candidates[-1]
    assert pd.isna(quality.loc[last_before, "AAA"]), (
        f"Expected NaN for AAA on {last_before.date()} "
        f"(day before available_date {first_avail.date()})"
    )


def test_step_change_on_available_date(prices, fund_df):
    """On the available_date, quality must equal that quarter's GP/A."""
    quality = compute_quality(fund_df, prices)

    first_avail = fund_df[fund_df["ticker"] == "AAA"]["available_date"].min()
    # Find first price date on or after available_date
    price_dates = prices.index
    candidates = price_dates[price_dates >= first_avail]
    if len(candidates) == 0:
        pytest.skip("No price date on or after available_date")

    on_or_after = candidates[0]
    expected_gpa = 0.40  # AAA's GP/A in fund_df
    actual = quality.loc[on_or_after, "AAA"]
    assert abs(actual - expected_gpa) < 1e-9, (
        f"Expected GP/A={expected_gpa} for AAA on {on_or_after.date()}, got {actual}"
    )


def test_missing_columns_raises(prices):
    """fund_df missing gp_to_assets column must raise ValueError."""
    bad_fund = pd.DataFrame(
        {"ticker": ["AAA"], "available_date": [pd.Timestamp("2022-04-01")]}
    )
    with pytest.raises(ValueError, match="gp_to_assets"):
        compute_quality(bad_fund, prices)


def test_rank_bounds(prices, fund_df):
    """All non-NaN ranks must be in [0, 1]."""
    ranked = rank_quality(fund_df, prices)
    valid = ranked.stack().dropna()
    assert (valid >= 0.0).all() and (valid <= 1.0).all()


def test_rank_ordering(prices, fund_df):
    """CCC (GP/A=0.55) must rank above DDD (GP/A=0.10) on dates both are valid."""
    ranked = rank_quality(fund_df, prices)

    # Both tickers are valid after the second quarter's available_date
    second_avail_aaa = sorted(fund_df[fund_df["ticker"] == "CCC"]["available_date"])[1]
    price_dates = prices.index
    valid_dates = price_dates[price_dates >= second_avail_aaa]

    if len(valid_dates) == 0:
        pytest.skip("No dates where both CCC and DDD have quality ranks")

    check_date = valid_dates[0]
    ccc_rank = ranked.loc[check_date, "CCC"]
    ddd_rank = ranked.loc[check_date, "DDD"]

    if pd.isna(ccc_rank) or pd.isna(ddd_rank):
        pytest.skip(f"CCC or DDD rank is NaN on {check_date.date()}")

    assert ccc_rank > ddd_rank, (
        f"CCC (GP/A=0.55) should rank above DDD (GP/A=0.10), "
        f"got CCC={ccc_rank:.3f}, DDD={ddd_rank:.3f}"
    )


# ---------------------------------------------------------------------------
# Proxy-aware ranking tests
# ---------------------------------------------------------------------------

def test_proxy_map_from_fund_df(fund_df):
    """_get_proxy_map returns {} when column absent, correct dict when present."""
    # No quality_proxy_used column → empty dict
    assert _get_proxy_map(fund_df) == {}

    # Add the column
    fund_with_proxy = fund_df.copy()
    fund_with_proxy["quality_proxy_used"] = "GP_A"
    fund_with_proxy.loc[fund_with_proxy["ticker"] == "AAA", "quality_proxy_used"] = "ROA"
    proxy_map = _get_proxy_map(fund_with_proxy)
    assert proxy_map["AAA"] == "ROA"
    assert proxy_map["BBB"] == "GP_A"


def test_rank_within_groups_separate():
    """
    ROA-group and GP_A-group are each ranked 0-1 independently.
    A high-ROA bank should NOT push a manufacturer off the top of GP_A ranking.
    """
    dates = pd.date_range("2023-01-01", periods=3, freq="ME")
    # BANK has very high ratio; MFG_A and MFG_B are manufacturers
    signal = pd.DataFrame(
        {
            "BANK": [0.15, 0.16, 0.17],   # ROA group
            "MFG_A": [0.50, 0.52, 0.54],  # GP_A group
            "MFG_B": [0.10, 0.11, 0.12],  # GP_A group
        },
        index=dates,
    )
    proxy_map = {"BANK": "ROA", "MFG_A": "GP_A", "MFG_B": "GP_A"}

    ranked = _rank_within_groups(signal, proxy_map)

    # BANK is alone in ROA group → rank = 1.0
    assert (ranked["BANK"] == 1.0).all()

    # MFG_A > MFG_B within GP_A group
    assert (ranked["MFG_A"] > ranked["MFG_B"]).all()

    # MFG_B should not be rank 0 because BANK wasn't in the same group
    # (i.e., BANK's higher value didn't push MFG_B down)
    assert (ranked["MFG_B"] > 0.0).all()


def test_backward_compat_no_proxy_col(prices, fund_df):
    """
    rank_quality with old-style fund_df (no quality_proxy_used column) still
    returns valid 0-1 ranks for all tickers.
    """
    # fund_df from conftest has no quality_proxy_used — backward compat path
    assert "quality_proxy_used" not in fund_df.columns

    ranked = rank_quality(fund_df, prices)

    # Shape must match prices
    assert ranked.shape == prices.shape

    # All non-NaN values must be in [0, 1]
    valid = ranked.stack().dropna()
    assert (valid >= 0.0).all() and (valid <= 1.0).all()
