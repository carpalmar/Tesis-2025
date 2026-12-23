"""Unified evaluation metrics for point, interval (range), and directional forecasts."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score


# -----------------------------------------------------------------------------
# Point forecast metrics
# -----------------------------------------------------------------------------

def levels_to_returns(y_level: np.ndarray, y_prev_level: np.ndarray) -> np.ndarray:
    """Convert price levels to 1-step log returns."""
    return np.log(np.asarray(y_level, dtype=float) / np.asarray(y_prev_level, dtype=float))


def returns_to_levels(y_ret: np.ndarray, y_prev_level: np.ndarray) -> np.ndarray:
    """Convert 1-step log returns back to price levels."""
    return np.asarray(y_prev_level, dtype=float) * np.exp(np.asarray(y_ret, dtype=float))


def calculate_mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """Mean Absolute Scaled Error relative to the in-sample naive random-walk MAE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if not np.any(mask):
        return float("nan")

    mae_model = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
    naive_diffs = np.abs(np.diff(y_train[~np.isnan(y_train)]))
    mae_naive = float(np.mean(naive_diffs)) if len(naive_diffs) > 0 else 0.0
    return mae_model / mae_naive if mae_naive > 0 else float("inf")


def calculate_da(y_true_ret: np.ndarray, y_pred_ret: np.ndarray) -> float:
    """Directional Accuracy (%) comparing signs of actual vs predicted returns."""
    y_true = np.asarray(y_true_ret, dtype=float)
    y_pred = np.asarray(y_pred_ret, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])) * 100.0)


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error ignoring NaNs."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]))) if np.any(mask) else float("nan")


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error ignoring NaNs."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))) if np.any(mask) else float("nan")


class FXMetrics:
    """Standardized evaluation suite for USD/PEN forecasting models."""

    @staticmethod
    def evaluate_returns(
        y_true_ret: np.ndarray,
        y_pred_ret: np.ndarray,
        y_train_ret: np.ndarray,
    ) -> Dict[str, float]:
        return {
            "MASE": calculate_mase(y_true_ret, y_pred_ret, y_train_ret),
            "DA": calculate_da(y_true_ret, y_pred_ret),
            "MAE": calculate_mae(y_true_ret, y_pred_ret),
            "RMSE": calculate_rmse(y_true_ret, y_pred_ret),
        }

    @staticmethod
    def evaluate_levels(
        y_true_level: np.ndarray,
        y_pred_level: np.ndarray,
        y_prev_level: np.ndarray,
        y_train_ret: np.ndarray,
    ) -> Dict[str, float]:
        y_true_ret = levels_to_returns(y_true_level, y_prev_level)
        y_pred_ret = levels_to_returns(y_pred_level, y_prev_level)
        metrics = FXMetrics.evaluate_returns(y_true_ret, y_pred_ret, y_train_ret)
        metrics["MAE_levels"] = calculate_mae(y_true_level, y_pred_level)
        metrics["RMSE_levels"] = calculate_rmse(y_true_level, y_pred_level)
        return metrics


# -----------------------------------------------------------------------------
# Interval / Range forecast metrics (Medium-term thesis extension)
# -----------------------------------------------------------------------------

def interval_coverage(y_true: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability (PICP) in [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    return float(np.mean((y_true >= y_lower) & (y_true <= y_upper)))


def mean_interval_width(y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    """Mean Prediction Interval Width (MPIW)."""
    return float(np.mean(np.asarray(y_upper, dtype=float) - np.asarray(y_lower, dtype=float)))


def winkler_score(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Winkler interval score (lower is better) for a (1 - alpha) prediction interval."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)

    width = y_upper - y_lower
    below = np.where(y_true < y_lower, (2.0 / alpha) * (y_lower - y_true), 0.0)
    above = np.where(y_true > y_upper, (2.0 / alpha) * (y_true - y_upper), 0.0)
    return float(np.mean(width + below + above))


def pinball_loss(y_true: np.ndarray, y_pred_quantile: np.ndarray, quantile: float) -> float:
    """Quantile (pinball) loss for quantile ``q`` in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0, 1).")
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred_quantile, dtype=float)
    return float(np.mean(np.maximum(quantile * err, (quantile - 1.0) * err)))


def evaluate_intervals(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    confidence_level: float = 0.80,
) -> Dict[str, float]:
    """Compute PICP, MPIW, calibration error, and Winkler score for range forecasts."""
    alpha = 1.0 - confidence_level
    picp = interval_coverage(y_true, y_lower, y_upper)
    return {
        "PICP": picp,
        "target_coverage": confidence_level,
        "coverage_error": picp - confidence_level,
        "MPIW": mean_interval_width(y_lower, y_upper),
        "winkler_score": winkler_score(y_true, y_lower, y_upper, alpha=alpha),
    }


# -----------------------------------------------------------------------------
# Directional classification metrics (Medium-term thesis extension)
# -----------------------------------------------------------------------------

def evaluate_direction(
    y_true_ret: np.ndarray,
    direction_pred: np.ndarray,
    prob_up: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate binary up/down directional classification forecasts.

    Convention: ``y_true_up = (y_true_ret > 0).astype(int)``,
    ``pred_up = (direction_pred > 0).astype(int)``.
    """
    y_true_up = (np.asarray(y_true_ret, dtype=float) > 0).astype(int)
    pred_up = (np.asarray(direction_pred, dtype=float) > 0).astype(int)

    res: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_up, pred_up) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_up, pred_up) * 100.0),
        "precision_up": float(precision_score(y_true_up, pred_up, zero_division=0)),
        "recall_up": float(recall_score(y_true_up, pred_up, zero_division=0)),
        "f1_up": float(f1_score(y_true_up, pred_up, zero_division=0)),
    }
    if prob_up is not None:
        p = np.clip(np.asarray(prob_up, dtype=float), 0.0, 1.0)
        res["brier_score"] = float(np.mean((p - y_true_up) ** 2))
    return res
