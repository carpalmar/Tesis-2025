"""Unified anti-leakage FeatureEngineer replacing notebook-level duplicates."""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from usdpen_forecast.config import DataConfig, FeaturesConfig
from usdpen_forecast.data.loader import has_bid_ask_columns
from usdpen_forecast.features.bid_ask import BidAskFeatures
from usdpen_forecast.features.technical import TechnicalFeatures

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """End-to-end feature pipeline for USD/PEN forecasting without data leakage.

    Produces:
      - ``PEN_target`` (price level at ``t``)
      - ``PEN_lag_1`` (price level at ``t-1``, for level <-> return conversions)
      - ``PEN_log_ret`` (log return ``log(PEN_t / PEN_{t-1})``)
      - ``PEN_BID`` / ``PEN_ASK`` preserved when present (for Bid-Ask trading backtest)
      - Lagged technical, macroeconomic, cyclical, and optional Bid-Ask exogenous features.
    """

    def __init__(
        self,
        data_cfg: Optional[DataConfig] = None,
        features_cfg: Optional[FeaturesConfig] = None,
    ) -> None:
        self.data_cfg = data_cfg or DataConfig()
        self.features_cfg = features_cfg or FeaturesConfig()

    @staticmethod
    def _add_cyclical_encoding(df: pd.DataFrame, col: str, period: int) -> None:
        df[f"{col}_sin"] = np.sin(2.0 * np.pi * df[col] / period)
        df[f"{col}_cos"] = np.cos(2.0 * np.pi * df[col] / period)

    def create_features(self, df_raw: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
        """Build the modeling DataFrame and record feature lists in ``df.attrs``."""
        df = df_raw.copy()
        date_col = self.data_cfg.date_col
        target_col = self.data_cfg.target_col

        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], dayfirst=self.data_cfg.dayfirst, format="mixed")
            df = df.set_index(date_col)
        df = df.sort_index()

        # 1. Target and lagged level
        df["PEN_target"] = df[target_col]
        df["PEN_lag_1"] = df[target_col].shift(1)
        df["PEN_log_ret"] = np.log(df[target_col] / df["PEN_lag_1"])

        # 2. Technical features strictly on shifted price/return series
        pen_shifted = df[target_col].shift(1)
        pen_ret_shifted = np.log(pen_shifted / pen_shifted.shift(1))
        tech = TechnicalFeatures.create_all_features(
            prices_shifted=pen_shifted,
            returns_shifted=pen_ret_shifted,
            use_garch=self.features_cfg.use_garch,
            garch_window=self.features_cfg.garch_window,
            rsi_period=self.features_cfg.rsi_period,
            macd_fast=self.features_cfg.macd_fast,
            macd_slow=self.features_cfg.macd_slow,
        )
        df = pd.concat([df, tech], axis=1)

        exog_features: List[str] = ["GARCH_vol", "RSI", "MACD_line"]

        # 3. Macroeconomic FX/commodity log returns (lagged by 1)
        for col in self.data_cfg.macro_return_cols:
            if col in df.columns:
                ret_col = np.log(df[col] / df[col].shift(1))
                lag_name = f"{col}_lag_1"
                df[lag_name] = ret_col.shift(1)
                exog_features.append(lag_name)

        # 4. Macroeconomic rate/index differences (lagged by 1)
        for col in self.data_cfg.macro_diff_cols:
            if col in df.columns:
                lag_name = f"{col}_lag_1"
                df[lag_name] = df[col].diff().shift(1)
                exog_features.append(lag_name)

        # 5. Optional Bid-Ask exogenous features (strictly lagged by 1)
        bid_col, ask_col = self.data_cfg.bid_col, self.data_cfg.ask_col
        bid_ask_exog_cols: List[str] = []
        if self.features_cfg.use_bid_ask_exog and has_bid_ask_columns(df, bid_col, ask_col):
            ba_feats = BidAskFeatures.create_features(
                bid=df[bid_col],
                ask=df[ask_col],
                ma_windows=self.features_cfg.bid_ask_ma_windows,
                zscore_window=self.features_cfg.bid_ask_zscore_window,
            )
            df = pd.concat([df, ba_feats], axis=1)
            bid_ask_exog_cols = list(ba_feats.columns)
            exog_features.extend(bid_ask_exog_cols)
            logger.info("Added %d Bid-Ask exogenous features: %s", len(bid_ask_exog_cols), bid_ask_exog_cols)

        # 6. Cyclical calendar features
        df["month"] = df.index.month
        df["day_of_week"] = df.index.day_of_week
        df["quarter"] = df.index.quarter
        self._add_cyclical_encoding(df, "month", 12)
        self._add_cyclical_encoding(df, "day_of_week", 7)
        self._add_cyclical_encoding(df, "quarter", 4)
        cyclical_cols = [
            "month_sin", "month_cos",
            "day_of_week_sin", "day_of_week_cos",
            "quarter_sin", "quarter_cos",
        ]
        exog_features.extend(cyclical_cols)

        # Preserve Bid-Ask raw quotes alongside targets for downstream trading evaluation
        keep_cols = ["PEN_target", "PEN_lag_1", "PEN_log_ret"]
        if has_bid_ask_columns(df, bid_col, ask_col):
            keep_cols.extend([bid_col, ask_col])
        keep_cols.extend(exog_features)

        df_out = df[keep_cols].dropna() if dropna else df[keep_cols].copy()
        self._validate_no_leakage(df_out, exog_features)

        df_out.attrs["all_exog_features"] = exog_features
        df_out.attrs["bid_ask_exog_features"] = bid_ask_exog_cols
        return df_out

    @staticmethod
    def _validate_no_leakage(df: pd.DataFrame, exog_features: List[str]) -> None:
        """Guard against accidental target leakage in exogenous features."""
        if len(df) < 5:
            return
        for feat in exog_features:
            if feat in df.columns and df[feat].std() > 0:
                corr_lvl = df["PEN_target"].corr(df[feat])
                corr_ret = df["PEN_log_ret"].corr(df[feat])
                if abs(corr_lvl) > 0.99 or abs(corr_ret) > 0.99:
                    raise ValueError(
                        f"Potential data leakage detected in '{feat}' "
                        f"(corr_level={corr_lvl:.4f}, corr_ret={corr_ret:.4f})."
                    )
