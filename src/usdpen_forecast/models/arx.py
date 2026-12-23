"""Refactored ARX econometric baseline with optional Bid-Ask exogenous support and conformal intervals."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from usdpen_forecast.models.base import BaseForecaster, ForecastResult, register_model


@register_model("ARX")
class ARXForecaster(BaseForecaster):
    """Autoregressive model with exogenous variables (AR(p) + X).

    Replaces the duplicated ARX baseline from ``BASE FORECAST.ipynb`` with a
    clean, leak-free implementation that:
      - Accepts any exogenous columns (e.g., ``UST10Y_lag_1``, ``RSI``, and
        optional Bid-Ask spread features like ``bid_ask_spread_bps_lag_1``).
      - Produces point return forecasts, directional signs, and empirical
        residual-based prediction intervals (conformal range prototype).
    """

    name = "ARX"
    prediction_type = "log_returns"

    def __init__(
        self,
        lags: int = 21,
        alpha: float = 1e-4,
        confidence_level: float = 0.80,
    ) -> None:
        self.lags = lags
        self.alpha = alpha
        self.confidence_level = confidence_level
        self._scaler = StandardScaler()
        self._model = Ridge(alpha=alpha)
        self._target_col: str = "PEN_log_ret"
        self._exog_cols: List[str] = []
        self._residual_quantile: float = 0.0
        self._train_tail: Optional[pd.Series] = None

    def _build_design_matrix(
        self,
        df: pd.DataFrame,
        target_col: str,
        exog_cols: List[str],
        history_tail: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        series = df[target_col]
        if history_tail is not None and len(history_tail) > 0:
            combined = pd.concat([history_tail.tail(self.lags), series])
            lag_df = pd.DataFrame(
                {f"ar_lag_{k}": combined.shift(k) for k in range(1, self.lags + 1)},
                index=combined.index,
            ).loc[df.index]
        else:
            lag_df = pd.DataFrame(
                {f"ar_lag_{k}": series.shift(k) for k in range(1, self.lags + 1)},
                index=df.index,
            )

        if exog_cols:
            present = [c for c in exog_cols if c in df.columns]
            return pd.concat([lag_df, df[present]], axis=1)
        return lag_df

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "PEN_log_ret",
        exog_cols: Optional[List[str]] = None,
    ) -> "ARXForecaster":
        self._target_col = target_col
        self._exog_cols = list(exog_cols or [])

        X = self._build_design_matrix(train_df, target_col, self._exog_cols)
        y = train_df[target_col]
        valid = X.notna().all(axis=1) & y.notna()

        X_fit = self._scaler.fit_transform(X.loc[valid].values)
        y_fit = y.loc[valid].values
        self._model.fit(X_fit, y_fit)

        # Calibrate symmetric residual quantile for interval/range forecasts
        in_sample_resid = np.abs(y_fit - self._model.predict(X_fit))
        self._residual_quantile = float(np.quantile(in_sample_resid, self.confidence_level))
        self._train_tail = train_df[target_col].tail(self.lags).copy()
        return self

    def predict(self, test_df: pd.DataFrame) -> ForecastResult:
        X = self._build_design_matrix(
            test_df,
            self._target_col,
            self._exog_cols,
            history_tail=self._train_tail,
        )
        X_scaled = self._scaler.transform(X.fillna(0.0).values)
        y_pred = self._model.predict(X_scaled)
        y_lower = y_pred - self._residual_quantile
        y_upper = y_pred + self._residual_quantile
        direction = np.where(y_pred > 0, 1, -1)

        dates = test_df.index if isinstance(test_df.index, pd.DatetimeIndex) else test_df["Dates"].values
        return ForecastResult(
            model_name=self.name,
            dates=dates,
            y_pred=y_pred,
            prediction_type=self.prediction_type,
            y_lower=y_lower,
            y_upper=y_upper,
            confidence_level=self.confidence_level,
            direction_pred=direction,
            metadata={"lags": self.lags, "exog_cols": self._exog_cols},
        )
