"""Tests for point, interval/range, directional metrics, and heterogeneous ensembles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from usdpen_forecast.evaluation.ensemble import EnsembleEvaluator
from usdpen_forecast.evaluation.metrics import (
    FXMetrics,
    evaluate_direction,
    evaluate_intervals,
    levels_to_returns,
    pinball_loss,
    returns_to_levels,
)


def test_point_interval_and_directional_metrics() -> None:
    y_prev = np.array([3.70, 3.71, 3.70, 3.72])
    y_true_lvl = np.array([3.71, 3.70, 3.72, 3.73])
    y_ret = levels_to_returns(y_true_lvl, y_prev)
    assert np.allclose(returns_to_levels(y_ret, y_prev), y_true_lvl)

    y_train = np.array([0.001, -0.002, 0.003, -0.001, 0.002])
    m = FXMetrics.evaluate_returns(y_ret, y_ret, y_train)
    assert m["MASE"] == 0.0
    assert m["DA"] == 100.0

    # Interval / Range metrics
    iv = evaluate_intervals(y_ret, y_ret - 0.005, y_ret + 0.005, confidence_level=0.80)
    assert iv["PICP"] == 1.0
    assert np.isclose(iv["MPIW"], 0.01)
    assert np.isclose(iv["winkler_score"], 0.01)
    assert pinball_loss(y_ret, y_ret, quantile=0.5) == 0.0

    # Directional classification metrics
    d = evaluate_direction(y_ret, np.sign(y_ret), prob_up=(y_ret > 0).astype(float))
    assert d["accuracy"] == 100.0
    assert d["brier_score"] == 0.0


def test_ensemble_evaluator_with_oof_ridge() -> None:
    rng = np.random.default_rng(123)
    oof_dates = pd.bdate_range("2024-01-01", periods=50)
    hold_dates = pd.bdate_range("2025-04-01", periods=20)

    y_oof = rng.normal(0.0, 0.003, size=50)
    y_hold = rng.normal(0.0, 0.003, size=20)

    oof_data = {}
    df_eval = pd.DataFrame({"ds": hold_dates, "y_real": y_hold})
    models = ["TimesFM", "CatBoost", "ARX"]
    for i, m in enumerate(models):
        noise_scale = 0.0015 * (i + 1)
        oof_data[m] = pd.DataFrame(
            {"ds": oof_dates, "y_real": y_oof, "y_pred": y_oof + rng.normal(0.0, noise_scale, size=50)}
        )
        df_eval[m] = y_hold + rng.normal(0.0, noise_scale, size=20)

    evaluator = EnsembleEvaluator(ridge_alpha=10.0, random_state=42)
    strategies, df_summary = evaluator.build_strategies(df_eval, models, y_train=y_oof, oof_data=oof_data, top_k=2)

    assert "Simple Average" in strategies
    assert "Weighted (1/MASE)" in strategies
    assert "Directional Vote" in strategies
    assert "Ridge Meta-Learner" in strategies
    assert evaluator.ridge_weights_ is not None
    assert len(df_summary) == len(strategies)
