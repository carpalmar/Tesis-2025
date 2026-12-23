"""Anti-leakage exogenous features derived from FX Bid-Ask quotes.

In FX markets (such as USD/PEN), the Bid-Ask spread encodes market liquidity,
dealer inventory risk, and short-term volatility regimes. All features computed
here are strictly lagged by at least 1 trading day (``shift(1)``) so that only
information available at time ``t-1`` is used to predict ``t``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


class BidAskFeatures:
    """Compute lagged Bid-Ask spread and microstructure exogenous variables."""

    @staticmethod
    def create_features(
        bid: pd.Series,
        ask: pd.Series,
        ma_windows: Sequence[int] = (5, 21),
        zscore_window: int = 21,
    ) -> pd.DataFrame:
        """Generate anti-leakage Bid-Ask exogenous features.

        Args:
            bid: Observed Bid price series (selling price of USD in PEN).
            ask: Observed Ask price series (buying price of USD in PEN).
            ma_windows: Rolling moving-average windows for relative spread (bps).
            zscore_window: Rolling window for spread z-score (liquidity stress).

        Returns:
            DataFrame indexed identically to ``bid`` with lagged features.
        """
        if not bid.index.equals(ask.index):
            raise ValueError("bid and ask series must share the same index.")
        if (ask < bid).any():
            raise ValueError("Invalid quotes detected: ask < bid.")

        # Shift BEFORE deriving rolling statistics to guarantee zero look-ahead leakage
        bid_lag = bid.shift(1)
        ask_lag = ask.shift(1)
        mid_lag = 0.5 * (bid_lag + ask_lag)

        spread_abs = ask_lag - bid_lag
        spread_bps = (spread_abs / mid_lag) * 10_000.0

        feats = pd.DataFrame(index=bid.index)
        feats["bid_ask_spread_abs_lag_1"] = spread_abs
        feats["bid_ask_spread_bps_lag_1"] = spread_bps
        feats["bid_ask_spread_change_lag_1"] = spread_bps.diff()

        for w in ma_windows:
            feats[f"bid_ask_spread_ma_{w}_lag_1"] = spread_bps.rolling(window=w, min_periods=w).mean()

        roll_mean = spread_bps.rolling(window=zscore_window, min_periods=zscore_window).mean()
        roll_std = spread_bps.rolling(window=zscore_window, min_periods=zscore_window).std()
        feats["bid_ask_spread_zscore_lag_1"] = (spread_bps - roll_mean) / roll_std.replace(0.0, np.nan)
        feats["bid_ask_spread_zscore_lag_1"] = feats["bid_ask_spread_zscore_lag_1"].fillna(0.0)

        return feats
