#!/usr/bin/env python3
"""Unified evaluation CLI: individual models, ensembles, and Bid-Ask trading backtests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from usdpen_forecast.config import load_config
from usdpen_forecast.data import (
    has_bid_ask_columns,
    load_fx_dataset,
    load_model_predictions,
    load_oof_predictions,
    split_train_holdout,
)
from usdpen_forecast.evaluation import (
    EnsembleEvaluator,
    FXMetrics,
    compare_mid_vs_bid_ask,
    spread_sensitivity_analysis,
)
from usdpen_forecast.visualization import plot_mase_vs_da


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate USD/PEN models, ensembles, and Bid-Ask trading PnL.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--spread-aware-filter", action="store_true", help="Only trade when expected return > spread.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config, base_dir=repo_root)

    df_data = load_fx_dataset(cfg.paths.data_file, cfg.data)
    train_df, holdout_df = split_train_holdout(df_data, n_holdout=cfg.n_holdout)

    y_train = train_df["PEN_log_ret"].dropna().values
    y_holdout = holdout_df["PEN_log_ret"].values

    preds = load_model_predictions(cfg.selected_models, cfg.paths.predictions_dir)
    oof_data = load_oof_predictions(cfg.selected_models, cfg.paths.oof_dir)

    df_eval = pd.DataFrame(
        {
            "ds": holdout_df[cfg.data.date_col].values,
            "y_real": y_holdout,
        }
    )
    df_eval["_date"] = pd.to_datetime(df_eval["ds"]).dt.date

    available_models = []
    for m in cfg.selected_models:
        if m not in preds:
            continue
        df_p = preds[m][["ds", "y_pred"]].copy()
        df_p["_date"] = pd.to_datetime(df_p["ds"]).dt.date
        df_eval = df_eval.merge(df_p[["_date", "y_pred"]].rename(columns={"y_pred": m}), on="_date", how="left")
        available_models.append(m)

    df_eval = df_eval.drop(columns=["_date"])
    if not available_models:
        raise RuntimeError(f"No model prediction CSVs found in {cfg.paths.predictions_dir}")

    # 1. Individual model metrics
    rows = []
    for m in available_models:
        metrics = FXMetrics.evaluate_returns(y_holdout, df_eval[m].values, y_train)
        rows.append({"Model": m, **metrics})
    df_metrics = pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)

    # 2. Ensemble strategies
    ens = EnsembleEvaluator(random_state=cfg.random_state)
    strategies, df_ensemble = ens.build_strategies(df_eval, available_models, y_train, oof_data=oof_data)

    # 3. Bid-Ask Trading Evaluation (Gross Mid vs Net Bid-Ask)
    mid_close = holdout_df[cfg.data.target_col].values
    mid_prev = df_data[cfg.data.target_col].shift(1).iloc[-cfg.n_holdout :].values
    has_ba = has_bid_ask_columns(holdout_df, cfg.data.bid_col, cfg.data.ask_col)
    bid_close = holdout_df[cfg.data.bid_col].values if has_ba else None
    ask_close = holdout_df[cfg.data.ask_col].values if has_ba else None
    bid_prev = df_data[cfg.data.bid_col].shift(1).iloc[-cfg.n_holdout :].values if has_ba else None
    ask_prev = df_data[cfg.data.ask_col].shift(1).iloc[-cfg.n_holdout :].values if has_ba else None

    all_preds = {m: df_eval[m].values for m in available_models}
    for s_name, s_pred in strategies.items():
        all_preds[f"Ensemble: {s_name}"] = s_pred

    df_trading = compare_mid_vs_bid_ask(
        dates=df_eval["ds"].values,
        mid_close=mid_close,
        mid_prev=mid_prev,
        model_predictions=all_preds,
        bid_close=bid_close,
        ask_close=ask_close,
        bid_prev=bid_prev,
        ask_prev=ask_prev,
        trading_cfg=cfg.trading,
        spread_aware_filter=args.spread_aware_filter,
    )

    # Save tables & figure
    cfg.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(cfg.paths.tables_dir / "model_metrics.csv", index=False)
    df_ensemble.to_csv(cfg.paths.tables_dir / "ensemble_metrics.csv", index=False)
    df_trading.to_csv(cfg.paths.tables_dir / "trading_mid_vs_bid_ask.csv", index=False)

    best_model_name = df_metrics.iloc[0]["Model"]
    df_sens = spread_sensitivity_analysis(
        dates=df_eval["ds"].values,
        mid_close=mid_close,
        mid_prev=mid_prev,
        y_pred_ret=df_eval[best_model_name].values,
        model_name=best_model_name,
        trading_cfg=cfg.trading,
        spread_aware_filter=args.spread_aware_filter,
    )
    df_sens.to_csv(cfg.paths.tables_dir / f"spread_sensitivity_{best_model_name}.csv", index=False)

    plot_mase_vs_da(df_metrics, df_ensemble, save_path=cfg.paths.figures_dir / "mase_vs_da.png")

    print("\n=== INDIVIDUAL MODEL METRICS ===")
    print(df_metrics.to_string(index=False))
    print("\n=== ENSEMBLE STRATEGIES ===")
    print(df_ensemble.to_string(index=False))
    print("\n=== TRADING EVALUATION: MID vs BID-ASK ===")
    print(df_trading.to_string(index=False))


if __name__ == "__main__":
    main()
