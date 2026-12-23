"""Publication-ready plotting utilities for thesis figures (MASE vs DA, Bid-Ask PnL)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd

from usdpen_forecast.evaluation.trading import BacktestResult

MODEL_COLORS: Dict[str, str] = {
    "TimesFM": "#2E86AB",
    "CatBoost": "#A23B72",
    "ARX": "#F18F01",
    "NBEATSx": "#C73E1D",
    "MOIRAI": "#3B1F2B",
    "Ensemble": "#2ECC71",
    "Real": "#1A1A2E",
}


def plot_mase_vs_da(
    df_metrics: pd.DataFrame,
    df_ensemble: Optional[pd.DataFrame] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot MASE vs Directional Accuracy trade-off for individual and ensemble models."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axhline(y=50.0, color="#E74C3C", linestyle="--", linewidth=1.2, alpha=0.7, label="Random DA (50%)")
    ax.axvline(x=1.0, color="#3498DB", linestyle="--", linewidth=1.2, alpha=0.7, label="Naive MASE (1.0)")

    for _, row in df_metrics.iterrows():
        color = MODEL_COLORS.get(row["Model"], "#555555")
        ax.scatter(row["MASE"], row["DA"], s=180, color=color, edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(row["Model"], (row["MASE"], row["DA"]), xytext=(6, 6), textcoords="offset points", fontweight="bold", color=color)

    if df_ensemble is not None and not df_ensemble.empty:
        for _, row in df_ensemble.iterrows():
            ax.scatter(row["MASE"], row["DA"], s=140, marker="s", color=MODEL_COLORS["Ensemble"], edgecolors="white", linewidths=1.5, zorder=5)
            ax.annotate(row["Strategy"], (row["MASE"], row["DA"]), xytext=(6, -10), textcoords="offset points", fontsize=9, fontstyle="italic")

    ax.set_xlabel("MASE (menor es mejor)", fontweight="bold")
    ax.set_ylabel("Directional Accuracy % (mayor es mejor)", fontweight="bold")
    ax.set_title("Trade-off MASE vs Directional Accuracy (USD/PEN h=1)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def plot_bid_ask_equity_comparison(
    gross_result: BacktestResult,
    net_result: BacktestResult,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Compare cumulative PEN equity curves: frictionless Mid-price vs realistic Bid-Ask."""
    fig, ax = plt.subplots(figsize=(12, 6))
    eq_g = gross_result.equity_curve
    eq_n = net_result.equity_curve

    ax.plot(eq_g["ds"], eq_g["equity_pen"], label=f"Sin Bid-Ask / Mid ({gross_result.total_return_pct:+.2f}%)", linewidth=2.0, linestyle="--", color="#2E86AB")
    ax.plot(eq_n["ds"], eq_n["equity_pen"], label=f"Con Bid-Ask ({net_result.total_return_pct:+.2f}%, spread ~{net_result.avg_spread_bps:.1f} bps)", linewidth=2.2, color="#C73E1D")
    ax.axhline(y=gross_result.initial_capital_pen, color="gray", linestyle=":", alpha=0.6)

    ax.set_xlabel("Fecha", fontweight="bold")
    ax.set_ylabel("Capital (PEN)", fontweight="bold")
    ax.set_title(f"Impacto del Spread Bid-Ask en Rentabilidad — {net_result.model_name}", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
