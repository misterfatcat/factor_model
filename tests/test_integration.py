"""
test_integration.py
-------------------
Full pipeline integration tests using synthetic data only — no network calls.
"""

import pandas as pd
import pytest
from openpyxl import load_workbook

from factors.momentum import rank_momentum
from factors.quality import rank_quality
from factors.composite import compute_composite, assign_quintiles, latest_summary
from screener.monthly_screen import write_excel, _add_trailing_returns, _format_for_output


def test_pipeline_runs_without_error(prices, fund_df, universe_df):
    """Full factor pipeline from raw prices to latest_summary must not raise."""
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)
    assert summary is not None


def test_pipeline_output_shape(prices, fund_df, universe_df):
    """latest_summary must have one row per ticker in universe_df."""
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)
    assert len(summary) == len(universe_df)


def test_pipeline_quintile_coverage(prices, fund_df, universe_df):
    """At least one stock must be in quintile 5 (top)."""
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)
    assert (summary["quintile"] == 5).any()


def test_pipeline_composite_in_range(prices, fund_df, universe_df):
    """All non-NaN composite scores must be in [0, 1]."""
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)

    valid_scores = summary["composite_score"].dropna()
    assert (valid_scores >= 0.0).all() and (valid_scores <= 1.0).all()


def test_pipeline_excel_round_trip(tmp_path, prices, fund_df, universe_df):
    """Full pipeline → write_excel → readable file with correct sheets and row counts."""
    mom_rank = rank_momentum(prices)
    qual_rank = rank_quality(fund_df, prices)
    composite = compute_composite(mom_rank, qual_rank)
    quintiles = assign_quintiles(composite, universe_df)
    summary = latest_summary(composite, mom_rank, qual_rank, quintiles, universe_df)

    # Add trailing returns and format (as run_screener would)
    summary = _add_trailing_returns(summary, prices)
    summary = _format_for_output(summary, universe_df)

    output_path = tmp_path / "integration_test.xlsx"
    write_excel(summary, output_path)

    # Verify it's a readable workbook
    wb = load_workbook(output_path)
    assert "All Stocks" in wb.sheetnames
    assert "Top 100" in wb.sheetnames

    ws = wb["All Stocks"]
    data_rows = ws.max_row - 1
    assert data_rows == len(summary)
