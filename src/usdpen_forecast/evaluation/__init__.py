"""Evaluation metrics (point, interval, direction), Bid-Ask trading backtest, and ensembles."""

from usdpen_forecast.evaluation.ensemble import EnsembleEvaluator, align_oof_predictions
from usdpen_forecast.evaluation.metrics import (
    FXMetrics,
    calculate_da,
    calculate_mae,
    calculate_mase,
    calculate_rmse,
    evaluate_direction,
    evaluate_intervals,
    interval_coverage,
    mean_interval_width,
    pinball_loss,
    winkler_score,
)
from usdpen_forecast.evaluation.trading import (
    BacktestResult,
    FXBidAskBacktester,
    compare_mid_vs_bid_ask,
    spread_sensitivity_analysis,
)

__all__ = [
    "BacktestResult",
    "EnsembleEvaluator",
    "FXBidAskBacktester",
    "FXMetrics",
    "align_oof_predictions",
    "calculate_da",
    "calculate_mae",
    "calculate_mase",
    "calculate_rmse",
    "compare_mid_vs_bid_ask",
    "evaluate_direction",
    "evaluate_intervals",
    "interval_coverage",
    "mean_interval_width",
    "pinball_loss",
    "spread_sensitivity_analysis",
    "winkler_score",
]
