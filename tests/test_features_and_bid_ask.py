"""Tests for data loading, Bid-Ask exogenous features, anti-leakage, and ARX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from usdpen_forecast.config import DataConfig, FeaturesConfig, load_config
from usdpen_forecast.data import attach_synthetic_bid_ask, has_bid_ask_columns, load_fx_dataset, split_train_holdout
from usdpen_forecast.features import BidAskFeatures, FeatureEngineer
from usdpen_forecast.models import ARXForecaster, list_registered_models


def _make_synthetic_fx_df(n: int = 120, with_bid_ask: bool = True, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    pen = 3.70 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n)))
    df = pd.DataFrame(
        {
            "Dates": dates,
            "PEN": pen,
            "MXN": 17.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, size=n))),
            "UST10Y": 4.2 + np.cumsum(rng.normal(0.0, 0.02, size=n)),
        }
    )
    if with_bid_ask:
        half_spread = rng.uniform(0.001, 0.003, size=n)
        df["PEN_BID"] = df["PEN"] - half_spread
        df["PEN_ASK"] = df["PEN"] + half_spread
    return df


def test_load_config_yaml() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
    cfg = load_config(cfg_path)
    assert cfg.horizon == 1
    assert cfg.n_holdout == 60
    assert cfg.data.bid_col == "PEN_BID"
    assert cfg.data.ask_col == "PEN_ASK"
    assert cfg.features.use_bid_ask_exog is True
    assert cfg.trading.fallback_spread_bps == 10.0


def test_load_fx_dataset_and_crossed_market_validation(tmp_path: Path) -> None:
    df = _make_synthetic_fx_df(n=40, with_bid_ask=True)
    csv_path = tmp_path / "DATA.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_fx_dataset(csv_path)
    assert has_bid_ask_columns(loaded)
    assert loaded.attrs["bid_ask_source"] == "observed"
    assert "PEN_log_ret" in loaded.columns

    # Crossed market (Ask < Bid) must raise ValueError
    df_bad = df.copy()
    df_bad.loc[5, "PEN_ASK"] = df_bad.loc[5, "PEN_BID"] - 0.01
    bad_csv = tmp_path / "BAD.csv"
    df_bad.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="crossed market"):
        load_fx_dataset(bad_csv)


def test_attach_synthetic_bid_ask() -> None:
    df = _make_synthetic_fx_df(n=20, with_bid_ask=False)
    assert not has_bid_ask_columns(df)

    df_syn = attach_synthetic_bid_ask(df, spread_bps=10.0)
    assert has_bid_ask_columns(df_syn)
    rel_spread_bps = ((df_syn["PEN_ASK"] - df_syn["PEN_BID"]) / df_syn["PEN"]) * 10_000.0
    assert np.allclose(rel_spread_bps.values, 10.0, atol=1e-6)


def test_bid_ask_features_are_strictly_anti_leakage() -> None:
    df = _make_synthetic_fx_df(n=60, with_bid_ask=True).set_index("Dates")
    feats_1 = BidAskFeatures.create_features(df["PEN_BID"], df["PEN_ASK"])

    # Perturb the LAST day's Bid/Ask quotes; features on the last day MUST NOT change
    df_mod = df.copy()
    df_mod.iloc[-1, df_mod.columns.get_loc("PEN_ASK")] += 0.50
    feats_2 = BidAskFeatures.create_features(df_mod["PEN_BID"], df_mod["PEN_ASK"])

    pd.testing.assert_frame_equal(feats_1, feats_2)


def test_feature_engineer_and_arx_end_to_end() -> None:
    df = _make_synthetic_fx_df(n=120, with_bid_ask=True)
    fe = FeatureEngineer(
        data_cfg=DataConfig(),
        features_cfg=FeaturesConfig(use_garch=False, use_bid_ask_exog=True),
    )
    df_feat = fe.create_features(df)

    ba_cols = df_feat.attrs["bid_ask_exog_features"]
    assert "bid_ask_spread_bps_lag_1" in ba_cols
    assert "bid_ask_spread_zscore_lag_1" in ba_cols
    assert "PEN_BID" in df_feat.columns and "PEN_ASK" in df_feat.columns

    train_df, holdout_df = split_train_holdout(df_feat, n_holdout=20)
    assert "ARX" in list_registered_models()

    model = ARXForecaster(lags=5, confidence_level=0.80)
    exog = ["UST10Y_lag_1", "RSI", "bid_ask_spread_bps_lag_1"]
    model.fit(train_df, target_col="PEN_log_ret", exog_cols=exog)
    res = model.predict(holdout_df)

    assert len(res.y_pred) == 20
    assert res.y_lower is not None and res.y_upper is not None
    assert np.all(res.y_lower <= res.y_pred)
    assert np.all(res.y_pred <= res.y_upper)
    assert res.direction_pred is not None
    assert set(np.unique(res.direction_pred)).issubset({-1, 1})
