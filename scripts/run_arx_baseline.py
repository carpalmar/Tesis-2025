#!/usr/bin/env python3
"""Run the refactored ARX baseline (with optional Bid-Ask exogenous features) and export predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from usdpen_forecast.config import load_config
from usdpen_forecast.data import (
    export_model_predictions,
    has_bid_ask_columns,
    load_fx_dataset,
    save_oof_predictions,
    split_train_holdout,
    walk_forward_splits,
)
from usdpen_forecast.evaluation import FXBidAskBacktester, FXMetrics, evaluate_intervals
from usdpen_forecast.features import FeatureEngineer
from usdpen_forecast.models import ARXForecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="Run refactored ARX baseline for USD/PEN h=1.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--lags", type=int, default=21)
    parser.add_argument("--use-bid-ask-exog", action="store_true", help="Include Bid-Ask spread exogs if available.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config, base_dir=repo_root)
    if args.use_bid_ask_exog:
        cfg.features.use_bid_ask_exog = True

    df_raw = load_fx_dataset(cfg.paths.data_file, cfg.data)
    fe = FeatureEngineer(cfg.data, cfg.features)
    df_feat = fe.create_features(df_raw)

    # Default baseline exogenous features (+ Bid-Ask exogs if present and enabled)
    exog_cols = [c for c in ["UST10Y_lag_1", "RSI"] if c in df_feat.columns]
    if cfg.features.use_bid_ask_exog:
        exog_cols.extend(df_feat.attrs.get("bid_ask_exog_features", []))

    train_df, holdout_df = split_train_holdout(df_feat, n_holdout=cfg.n_holdout)

    # 1. Walk-forward OOF predictions on train set
    oof_dates, oof_preds, oof_actuals = [], [], []
    for tr_slice, va_slice in walk_forward_splits(len(train_df), cfg.min_train_size, cfg.step_size):
        model_wf = ARXForecaster(lags=args.lags, confidence_level=cfg.forecast_modes.interval_confidence_level)
        model_wf.fit(train_df.iloc[tr_slice], target_col="PEN_log_ret", exog_cols=exog_cols)
        res_va = model_wf.predict(train_df.iloc[va_slice])
        oof_dates.extend(res_va.dates)
        oof_preds.extend(res_va.y_pred)
        oof_actuals.extend(train_df.iloc[va_slice]["PEN_log_ret"].values)

    save_oof_predictions(
        predictions=oof_preds,
        dates=oof_dates,
        actuals=oof_actuals,
        model_name="ARX",
        prediction_type="log_returns",
        metadata={"lags": args.lags, "exog_cols": exog_cols},
        output_dir=cfg.paths.oof_dir,
    )

    # 2. Final fit on full train + holdout prediction (point + interval + direction)
    model = ARXForecaster(lags=args.lags, confidence_level=cfg.forecast_modes.interval_confidence_level)
    model.fit(train_df, target_col="PEN_log_ret", exog_cols=exog_cols)
    res_holdout = model.predict(holdout_df)

    export_model_predictions(
        dates=res_holdout.dates,
        y_pred=res_holdout.y_pred,
        y_lower=res_holdout.y_lower,
        y_upper=res_holdout.y_upper,
        direction_pred=res_holdout.direction_pred,
        model_name="ARX",
        prediction_type="log_returns",
        output_dir=cfg.paths.predictions_dir,
    )

    # 3. Statistical + Interval + Bid-Ask Trading Evaluation
    y_train_ret = train_df["PEN_log_ret"].values
    y_holdout_ret = holdout_df["PEN_log_ret"].values
    pt_metrics = FXMetrics.evaluate_returns(y_holdout_ret, res_holdout.y_pred, y_train_ret)
    iv_metrics = evaluate_intervals(
        y_holdout_ret, res_holdout.y_lower, res_holdout.y_upper, cfg.forecast_modes.interval_confidence_level
    )

    bt = FXBidAskBacktester(cfg.trading)
    has_ba = has_bid_ask_columns(holdout_df, cfg.data.bid_col, cfg.data.ask_col)
    bid_close = holdout_df[cfg.data.bid_col].values if has_ba else None
    ask_close = holdout_df[cfg.data.ask_col].values if has_ba else None
    bid_prev = df_feat[cfg.data.bid_col].shift(1).loc[holdout_df.index].values if has_ba else None
    ask_prev = df_feat[cfg.data.ask_col].shift(1).loc[holdout_df.index].values if has_ba else None

    gross = bt.run(
        dates=holdout_df.index,
        mid_close=holdout_df["PEN_target"].values,
        mid_prev=holdout_df["PEN_lag_1"].values,
        y_pred_ret=res_holdout.y_pred,
        use_bid_ask=False,
        model_name="ARX",
    )
    net = bt.run(
        dates=holdout_df.index,
        mid_close=holdout_df["PEN_target"].values,
        mid_prev=holdout_df["PEN_lag_1"].values,
        y_pred_ret=res_holdout.y_pred,
        bid_close=bid_close,
        ask_close=ask_close,
        bid_prev=bid_prev,
        ask_prev=ask_prev,
        use_bid_ask=True,
        model_name="ARX",
    )

    print("=== ARX Holdout Evaluation ===")
    print(f"Exogenous features: {exog_cols}")
    print(f"Point Metrics:    {pt_metrics}")
    print(f"Interval Metrics: {iv_metrics}")
    print(f"Trading (Mid):    {gross.summary_dict()}")
    print(f"Trading (BidAsk): {net.summary_dict()}")


if __name__ == "__main__":
    main()
