"""Anti-leakage wide-to-long formatter and scaler for NeuralForecast models (NBEATSx, TiDE, NHITS)."""

from __future__ import annotations

from typing import List

import pandas as pd
from sklearn.preprocessing import StandardScaler


class NeuralForecastFormatter:
    """Converts wide DataFrames to NeuralForecast long format with leak-free scaling."""

    def __init__(self, unique_id: str = "PEN") -> None:
        self.unique_id = unique_id
        self.scaler = StandardScaler()
        self.exog_to_scale: List[str] = []
        self.exog_no_scale: List[str] = []
        self.fitted: bool = False

    def format_to_long(
        self,
        df: pd.DataFrame,
        target_col: str = "PEN_target",
        exog_features: List[str] | None = None,
    ) -> pd.DataFrame:
        exog_features = exog_features or []
        df_long = pd.DataFrame(
            {
                "unique_id": self.unique_id,
                "ds": df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df["Dates"]),
                "y": df[target_col].values,
            }
        )
        for col in exog_features:
            if col in df.columns:
                df_long[col] = df[col].values
        return df_long.reset_index(drop=True)

    def fit_scaler(
        self,
        train_df: pd.DataFrame,
        exog_to_scale: List[str],
        exog_no_scale: List[str] | None = None,
    ) -> "NeuralForecastFormatter":
        self.exog_to_scale = [c for c in exog_to_scale if c in train_df.columns]
        self.exog_no_scale = list(exog_no_scale or [])
        if self.exog_to_scale:
            self.scaler.fit(train_df[self.exog_to_scale])
            self.fitted = True
        return self

    def transform_scaler(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.fitted and self.exog_to_scale:
            out[self.exog_to_scale] = self.scaler.transform(out[self.exog_to_scale])
        return out
