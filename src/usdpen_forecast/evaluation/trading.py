"""Bid-Ask aware FX trading backtester for USD/PEN buy/sell economic evaluation.

Measures the economic profitability of buying and selling USD/PEN based on
model forecasts while explicitly accounting for market execution mechanics:
  - Buying USD (entering long USD from PEN cash) executes at the **Ask** price.
  - Selling USD (liquidating USD back to PEN cash) executes at the **Bid** price.
  - Holding an existing position incurs zero additional spread cost.
  - Optional spread-aware entry filter avoids trading when the expected return
    does not overcome the Bid-Ask spread cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from usdpen_forecast.config import TradingConfig


@dataclass
class BacktestResult:
    """Structured output of a single FX trading backtest."""

    model_name: str
    use_bid_ask: bool
    initial_capital_pen: float
    final_capital_pen: float
    total_pnl_pen: float
    total_return_pct: float
    annualized_sharpe: float
    annualized_sortino: float
    max_drawdown_pct: float
    n_trades: int
    win_rate_pct: float
    avg_spread_bps: float
    total_spread_cost_pen: float
    equity_curve: pd.DataFrame

    def summary_dict(self) -> Dict[str, float | str | bool | int]:
        return {
            "Model": self.model_name,
            "BidAsk": self.use_bid_ask,
            "Final_PEN": round(self.final_capital_pen, 2),
            "PnL_PEN": round(self.total_pnl_pen, 2),
            "Return_%": round(self.total_return_pct, 4),
            "Sharpe": round(self.annualized_sharpe, 3),
            "Sortino": round(self.annualized_sortino, 3),
            "MaxDD_%": round(self.max_drawdown_pct, 4),
            "Trades": self.n_trades,
            "WinRate_%": round(self.win_rate_pct, 2),
            "AvgSpread_bps": round(self.avg_spread_bps, 2),
            "SpreadCost_PEN": round(self.total_spread_cost_pen, 2),
        }


class FXBidAskBacktester:
    """Spot USD/PEN buy/sell backtester with explicit Bid-Ask execution.

    Timeline for each day ``t`` (for ``t = 0, ..., T-1``):
      - Before market move on day ``t`` (i.e., at close of ``t-1``), the model
        issues a forecast for day ``t`` (`y_pred_ret[t]` or `signal[t]`).
      - Execution occurs at the available quotes at the decision point
        (`bid_exec[t]`, `ask_exec[t]`), which correspond to the previous close's
        quotes (`PEN_BID.shift(1)`, `PEN_ASK.shift(1)`).
      - At the end of day ``t``, the portfolio is marked to market at `bid_close[t]`
        (liquidation value of USD in PEN) if holding USD, or cash if holding PEN.
    """

    def __init__(self, config: Optional[TradingConfig] = None) -> None:
        self.cfg = config or TradingConfig()

    @staticmethod
    def _build_quotes(
        mid: np.ndarray,
        bid: Optional[np.ndarray],
        ask: Optional[np.ndarray],
        use_bid_ask: bool,
        fallback_spread_bps: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        mid = np.asarray(mid, dtype=float)
        if not use_bid_ask:
            return mid.copy(), mid.copy()

        if bid is not None and ask is not None:
            bid_arr = np.asarray(bid, dtype=float)
            ask_arr = np.asarray(ask, dtype=float)
            if np.any(ask_arr < bid_arr):
                raise ValueError("Invalid quotes: ask < bid encountered in backtest.")
            return bid_arr, ask_arr

        half_rel = (fallback_spread_bps / 10_000.0) / 2.0
        return mid * (1.0 - half_rel), mid * (1.0 + half_rel)

    def run(
        self,
        dates: Sequence,
        mid_close: np.ndarray,
        mid_prev: np.ndarray,
        y_pred_ret: Optional[np.ndarray] = None,
        signal: Optional[np.ndarray] = None,
        bid_close: Optional[np.ndarray] = None,
        ask_close: Optional[np.ndarray] = None,
        bid_prev: Optional[np.ndarray] = None,
        ask_prev: Optional[np.ndarray] = None,
        use_bid_ask: bool = True,
        spread_aware_filter: bool = False,
        fallback_spread_bps: Optional[float] = None,
        model_name: str = "Model",
    ) -> BacktestResult:
        """Run a spot USD/PEN buy/sell backtest.

        Args:
            dates: Evaluation dates of length T.
            mid_close: Realized mid/reference price at end of day ``t``.
            mid_prev: Mid/reference price at decision time ``t-1``.
            y_pred_ret: Predicted 1-step log return for day ``t``.
            signal: Optional precomputed directional signal (+1 = buy/hold USD,
                0 = hold PEN cash). If None, derived from ``y_pred_ret``.
            bid_close / ask_close: Observed Bid/Ask quotes at end of day ``t``.
            bid_prev / ask_prev: Observed Bid/Ask quotes at decision time ``t-1``.
            use_bid_ask: If False, executes frictionlessly at mid prices (legacy).
            spread_aware_filter: If True and ``y_pred_ret`` is given, only buys USD
                when predicted return exceeds the relative spread + ``min_edge_over_spread``.
            fallback_spread_bps: Overrides ``config.fallback_spread_bps`` if quotes absent.
            model_name: Label for reporting.
        """
        if y_pred_ret is None and signal is None:
            raise ValueError("Either y_pred_ret or signal must be provided.")

        spread_bps_fallback = (
            self.cfg.fallback_spread_bps if fallback_spread_bps is None else fallback_spread_bps
        )
        b_prev, a_prev = self._build_quotes(mid_prev, bid_prev, ask_prev, use_bid_ask, spread_bps_fallback)
        b_close, a_close = self._build_quotes(mid_close, bid_close, ask_close, use_bid_ask, spread_bps_fallback)

        n = len(mid_close)
        mid_prev_arr = np.asarray(mid_prev, dtype=float)
        rel_spread_prev = (a_prev - b_prev) / mid_prev_arr
        avg_spread_bps = float(np.nanmean(rel_spread_prev) * 10_000.0)

        # Determine desired target position (1 = Long USD, 0 = Cash PEN)
        if signal is not None:
            target_pos = (np.asarray(signal, dtype=float) > 0).astype(int)
        else:
            pred = np.asarray(y_pred_ret, dtype=float)
            if spread_aware_filter and use_bid_ask:
                threshold = rel_spread_prev + self.cfg.min_edge_over_spread
                target_pos = np.where(pred > threshold, 1, 0)
            else:
                target_pos = np.where(pred > self.cfg.min_edge_over_spread, 1, 0)

        pen_cash = float(self.cfg.initial_capital_pen)
        usd_holding = 0.0
        position = 0
        n_trades = 0
        total_spread_cost_pen = 0.0

        records = []
        prev_equity = pen_cash
        trade_entry_equity: Optional[float] = None
        closed_trade_pnls = []

        for t in range(n):
            desired = int(target_pos[t])
            traded = False
            exec_price = np.nan

            # Execute transition at t-1 quotes (Ask to buy USD, Bid to sell USD)
            if desired == 1 and position == 0:
                exec_price = a_prev[t]
                # Half-spread friction relative to mid_prev
                half_spread_cost = pen_cash * ((a_prev[t] - mid_prev_arr[t]) / a_prev[t])
                total_spread_cost_pen += max(0.0, half_spread_cost)
                usd_holding = pen_cash / exec_price
                pen_cash = 0.0
                position = 1
                n_trades += 1
                traded = True
                trade_entry_equity = prev_equity
            elif desired == 0 and position == 1:
                exec_price = b_prev[t]
                half_spread_cost = usd_holding * (mid_prev_arr[t] - b_prev[t])
                total_spread_cost_pen += max(0.0, half_spread_cost)
                pen_cash = usd_holding * exec_price
                usd_holding = 0.0
                position = 0
                n_trades += 1
                traded = True
                if trade_entry_equity is not None:
                    closed_trade_pnls.append(pen_cash - trade_entry_equity)
                    trade_entry_equity = None

            # Mark-to-market at end of day t (liquidation value in PEN)
            equity = pen_cash + usd_holding * b_close[t]
            daily_ret = (equity / prev_equity) - 1.0 if prev_equity > 0 else 0.0
            prev_equity = equity

            records.append(
                {
                    "ds": dates[t],
                    "position": position,
                    "traded": traded,
                    "exec_price": exec_price,
                    "bid_close": b_close[t],
                    "ask_close": a_close[t],
                    "spread_bps": rel_spread_prev[t] * 10_000.0,
                    "equity_pen": equity,
                    "daily_return": daily_ret,
                }
            )

        # If still holding USD at the end of the horizon, record unrealized PnL for win rate
        if position == 1 and trade_entry_equity is not None:
            closed_trade_pnls.append(prev_equity - trade_entry_equity)

        eq_df = pd.DataFrame(records)
        final_capital = float(eq_df["equity_pen"].iloc[-1]) if n > 0 else self.cfg.initial_capital_pen
        total_pnl = final_capital - self.cfg.initial_capital_pen
        total_ret_pct = (total_pnl / self.cfg.initial_capital_pen) * 100.0

        daily_rets = eq_df["daily_return"].values
        ann_factor = np.sqrt(self.cfg.annualization_days)
        std_ret = float(np.std(daily_rets, ddof=1)) if n > 1 else 0.0
        sharpe = float((np.mean(daily_rets) / std_ret) * ann_factor) if std_ret > 0 else 0.0

        downside = daily_rets[daily_rets < 0]
        down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
        sortino = float((np.mean(daily_rets) / down_std) * ann_factor) if down_std > 0 else 0.0

        running_max = eq_df["equity_pen"].cummax()
        drawdowns = (eq_df["equity_pen"] - running_max) / running_max
        max_dd_pct = float(drawdowns.min() * 100.0) if n > 0 else 0.0

        win_rate = (
            float(np.mean([p > 0 for p in closed_trade_pnls]) * 100.0)
            if len(closed_trade_pnls) > 0
            else 0.0
        )

        return BacktestResult(
            model_name=model_name,
            use_bid_ask=use_bid_ask,
            initial_capital_pen=self.cfg.initial_capital_pen,
            final_capital_pen=final_capital,
            total_pnl_pen=total_pnl,
            total_return_pct=total_ret_pct,
            annualized_sharpe=sharpe,
            annualized_sortino=sortino,
            max_drawdown_pct=max_dd_pct,
            n_trades=n_trades,
            win_rate_pct=win_rate,
            avg_spread_bps=avg_spread_bps,
            total_spread_cost_pen=total_spread_cost_pen,
            equity_curve=eq_df,
        )


def compare_mid_vs_bid_ask(
    dates: Sequence,
    mid_close: np.ndarray,
    mid_prev: np.ndarray,
    model_predictions: Dict[str, np.ndarray],
    bid_close: Optional[np.ndarray] = None,
    ask_close: Optional[np.ndarray] = None,
    bid_prev: Optional[np.ndarray] = None,
    ask_prev: Optional[np.ndarray] = None,
    trading_cfg: Optional[TradingConfig] = None,
    spread_aware_filter: bool = False,
) -> pd.DataFrame:
    """Compare Gross (Mid-price) vs Net (Bid-Ask) trading performance for multiple models."""
    bt = FXBidAskBacktester(trading_cfg)
    rows = []
    for name, preds in model_predictions.items():
        res_mid = bt.run(
            dates=dates,
            mid_close=mid_close,
            mid_prev=mid_prev,
            y_pred_ret=preds,
            use_bid_ask=False,
            model_name=name,
        )
        res_ba = bt.run(
            dates=dates,
            mid_close=mid_close,
            mid_prev=mid_prev,
            y_pred_ret=preds,
            bid_close=bid_close,
            ask_close=ask_close,
            bid_prev=bid_prev,
            ask_prev=ask_prev,
            use_bid_ask=True,
            spread_aware_filter=spread_aware_filter,
            model_name=name,
        )
        rows.append(
            {
                "Model": name,
                "Gross_Return_%": round(res_mid.total_return_pct, 4),
                "Net_BidAsk_Return_%": round(res_ba.total_return_pct, 4),
                "Spread_Drag_%": round(res_ba.total_return_pct - res_mid.total_return_pct, 4),
                "Gross_Sharpe": round(res_mid.annualized_sharpe, 3),
                "Net_BidAsk_Sharpe": round(res_ba.annualized_sharpe, 3),
                "Trades": res_ba.n_trades,
                "AvgSpread_bps": round(res_ba.avg_spread_bps, 2),
                "SpreadCost_PEN": round(res_ba.total_spread_cost_pen, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("Net_BidAsk_Return_%", ascending=False).reset_index(drop=True)


def spread_sensitivity_analysis(
    dates: Sequence,
    mid_close: np.ndarray,
    mid_prev: np.ndarray,
    y_pred_ret: np.ndarray,
    spreads_bps: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0),
    model_name: str = "Model",
    trading_cfg: Optional[TradingConfig] = None,
    spread_aware_filter: bool = False,
) -> pd.DataFrame:
    """Evaluate how net profitability degrades across hypothetical Bid-Ask spread levels."""
    bt = FXBidAskBacktester(trading_cfg)
    rows = []
    for bps in spreads_bps:
        res = bt.run(
            dates=dates,
            mid_close=mid_close,
            mid_prev=mid_prev,
            y_pred_ret=y_pred_ret,
            use_bid_ask=(bps > 0),
            fallback_spread_bps=bps,
            spread_aware_filter=spread_aware_filter,
            model_name=model_name,
        )
        row = res.summary_dict()
        row["Spread_bps_Tested"] = float(bps)
        rows.append(row)
    return pd.DataFrame(rows)
