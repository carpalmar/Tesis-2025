"""Heterogeneous ensemble strategies (point and directional majority voting)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from usdpen_forecast.evaluation.metrics import calculate_da, calculate_mae, calculate_mase, calculate_rmse


def align_oof_predictions(
    oof_data: Dict[str, pd.DataFrame],
    model_names: Sequence[str],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[str]]:
    """Align OOF prediction DataFrames on their common dates."""
    available = [m for m in model_names if m in oof_data]
    if not available:
        return None, None, []

    common_dates = None
    for m in available:
        dates = set(pd.to_datetime(oof_data[m]["ds"]).dt.date)
        common_dates = dates if common_dates is None else common_dates.intersection(dates)

    if not common_dates:
        return None, None, available

    sorted_dates = sorted(common_dates)
    X_cols = []
    y_true = None
    for m in available:
        df_m = oof_data[m].copy()
        df_m["_date"] = pd.to_datetime(df_m["ds"]).dt.date
        df_m = df_m[df_m["_date"].isin(sorted_dates)].sort_values("_date").drop_duplicates("_date")
        X_cols.append(df_m["y_pred"].values)
        if y_true is None:
            y_true = df_m["y_real"].values

    return np.column_stack(X_cols), y_true, available


class EnsembleEvaluator:
    """Combines heterogeneous base models using statistical and meta-learning strategies."""

    def __init__(self, ridge_alpha: float = 100.0, random_state: int = 42) -> None:
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state
        self.ridge_model_: Optional[Ridge] = None
        self.ridge_weights_: Optional[pd.DataFrame] = None

    def build_strategies(
        self,
        df_eval: pd.DataFrame,
        model_names: Sequence[str],
        y_train: np.ndarray,
        oof_data: Optional[Dict[str, pd.DataFrame]] = None,
        top_k: int = 3,
    ) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
        """Compute ensemble forecasts and evaluate them against ``df_eval['y_real']``."""
        available = [m for m in model_names if m in df_eval.columns]
        if not available:
            raise ValueError("No selected model columns found in df_eval.")

        X_holdout = df_eval[available].values.astype(float)
        y_holdout = df_eval["y_real"].values.astype(float)

        # Compute base model OOF MASE when available (avoids holdout leakage in weights);
        # otherwise fall back to holdout MASE.
        model_mase: Dict[str, float] = {}
        for i, m in enumerate(available):
            if oof_data and m in oof_data:
                df_o = oof_data[m]
                model_mase[m] = calculate_mase(df_o["y_real"].values, df_o["y_pred"].values, y_train)
            else:
                model_mase[m] = calculate_mase(y_holdout, X_holdout[:, i], y_train)

        strategies: Dict[str, np.ndarray] = {}
        strategies["Simple Average"] = np.nanmean(X_holdout, axis=1)
        strategies["Median"] = np.nanmedian(X_holdout, axis=1)

        # Inverse-MASE weighted average
        inv_weights = np.array([1.0 / max(model_mase[m], 1e-8) for m in available], dtype=float)
        inv_weights /= inv_weights.sum()
        strategies["Weighted (1/MASE)"] = np.nansum(X_holdout * inv_weights[None, :], axis=1)

        # Top-K Average
        k = min(top_k, len(available))
        ranked = sorted(available, key=lambda m: model_mase[m])[:k]
        top_idx = [available.index(m) for m in ranked]
        strategies[f"Top {k} Average"] = np.nanmean(X_holdout[:, top_idx], axis=1)

        # Directional Majority Vote (sign consensus)
        signs = np.sign(X_holdout)
        strategies["Directional Vote"] = np.sign(np.nanmean(signs, axis=1)) * np.nanmean(
            np.abs(X_holdout), axis=1
        )

        # Ridge Meta-Learner trained strictly on aligned OOF predictions
        if oof_data:
            X_oof, y_oof, oof_models = align_oof_predictions(oof_data, available)
            if X_oof is not None and y_oof is not None and oof_models == available and len(y_oof) >= 10:
                valid_oof = ~(np.isnan(X_oof).any(axis=1) | np.isnan(y_oof))
                if valid_oof.sum() >= 10:
                    scaler = StandardScaler()
                    X_oof_s = scaler.fit_transform(X_oof[valid_oof])
                    X_hold_s = scaler.transform(np.nan_to_num(X_holdout, nan=0.0))
                    ridge = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
                    ridge.fit(X_oof_s, y_oof[valid_oof])
                    strategies["Ridge Meta-Learner"] = ridge.predict(X_hold_s)
                    self.ridge_model_ = ridge
                    self.ridge_weights_ = pd.DataFrame(
                        {
                            "Model": available,
                            "Weight": ridge.coef_,
                            "Abs_Weight": np.abs(ridge.coef_),
                        }
                    ).sort_values("Abs_Weight", ascending=False).reset_index(drop=True)

        rows = []
        for name, y_pred in strategies.items():
            rows.append(
                {
                    "Strategy": name,
                    "MASE": calculate_mase(y_holdout, y_pred, y_train),
                    "DA": calculate_da(y_holdout, y_pred),
                    "MAE": calculate_mae(y_holdout, y_pred),
                    "RMSE": calculate_rmse(y_holdout, y_pred),
                }
            )

        df_summary = pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)
        return strategies, df_summary
