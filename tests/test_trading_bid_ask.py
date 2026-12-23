"""Tests for Bid-Ask FX trading backtester, spread drag, and spread-aware filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from usdpen_forecast.config import TradingConfig
from usdpen_forecast.evaluation.trading import (
    FXBidAskBacktester,
    compare_mid_vs_bid_ask,
    spread_sensitivity_analysis,
)


def test_flat_market_round_trip_pays_exact_bid_ask_spread() -> None:
    """Buying USD at Ask and selling USD at Bid on a flat price loses exactly (1 - Bid/Ask)."""
    dates = pd.bdate_range("2025-01-01", periods=3)
    mid = np.array([3.70, 3.70, 3.70])
    bid = np.array([3.69, 3.69, 3.69])
    ask = np.array([3.71, 3.71, 3.71])

    # Day 0: buy USD (signal=1 at ask=3.71); Day 1: stay in USD (no extra spread); Day 2: sell USD (at bid=3.69)
    signal = np.array([1, 1, 0])

    bt = FXBidAskBacktester(TradingConfig(initial_capital_pen=100_000.0))
    res_mid = bt.run(dates=dates, mid_close=mid, mid_prev=mid, signal=signal, use_bid_ask=False, model_name="Test")
    res_ba = bt.run(
        dates=dates,
        mid_close=mid,
        mid_prev=mid,
        signal=signal,
        bid_close=bid,
        ask_close=ask,
        bid_prev=bid,
        ask_prev=ask,
        use_bid_ask=True,
        model_name="Test",
    )

    assert np.isclose(res_mid.final_capital_pen, 100_000.0, atol=1e-6)
    expected_final = 100_000.0 * (3.69 / 3.71)
    assert np.isclose(res_ba.final_capital_pen, expected_final, atol=1e-4)
    assert res_ba.n_trades == 2  # 1 buy + 1 sell (holding day 1 did NOT re-trade)
    assert res_ba.total_spread_cost_pen > 0.0


def test_spread_aware_filter_skips_tiny_unprofitable_predictions() -> None:
    """When predicted return (3 bps) is smaller than spread (20 bps), filter stays in cash."""
    dates = pd.bdate_range("2025-01-01", periods=5)
    mid = np.full(5, 3.70)
    y_pred_tiny = np.array([0.0003, -0.0003, 0.0003, -0.0003, 0.0003])  # 3 bps churn

    bt = FXBidAskBacktester(TradingConfig(initial_capital_pen=100_000.0, fallback_spread_bps=20.0))
    res_unfiltered = bt.run(
        dates=dates, mid_close=mid, mid_prev=mid, y_pred_ret=y_pred_tiny,
        use_bid_ask=True, spread_aware_filter=False, model_name="Churn",
    )
    res_filtered = bt.run(
        dates=dates, mid_close=mid, mid_prev=mid, y_pred_ret=y_pred_tiny,
        use_bid_ask=True, spread_aware_filter=True, model_name="Filtered",
    )

    assert res_unfiltered.n_trades > 0
    assert res_unfiltered.final_capital_pen < 100_000.0
    assert res_filtered.n_trades == 0
    assert np.isclose(res_filtered.final_capital_pen, 100_000.0, atol=1e-6)


def test_compare_mid_vs_bid_ask_and_sensitivity() -> None:
    rng = np.random.default_rng(7)
    n = 30
    dates = pd.bdate_range("2025-04-01", periods=n)
    mid_prev = 3.70 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    mid_close = mid_prev * np.exp(rng.normal(0.0002, 0.002, size=n))
    preds = {
        "ModelA": rng.normal(0.0, 0.002, size=n),
        "ModelB": np.sign(np.log(mid_close / mid_prev)) * 0.003,  # oracle-like direction
    }

    df_comp = compare_mid_vs_bid_ask(
        dates=dates,
        mid_close=mid_close,
        mid_prev=mid_prev,
        model_predictions=preds,
        trading_cfg=TradingConfig(fallback_spread_bps=10.0),
    )
    assert set(df_comp["Model"]) == {"ModelA", "ModelB"}
    assert (df_comp["Spread_Drag_%"] <= 0.0).all()

    df_sens = spread_sensitivity_analysis(
        dates=dates,
        mid_close=mid_close,
        mid_prev=mid_prev,
        y_pred_ret=preds["ModelA"],
        spreads_bps=(0.0, 10.0, 30.0),
        model_name="ModelA",
    )
    assert list(df_sens["Spread_bps_Tested"]) == [0.0, 10.0, 30.0]
    assert df_sens["Return_%"].iloc[0] >= df_sens["Return_%"].iloc[-1]
