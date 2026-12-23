"""Anti-leakage technical indicators (GARCH(1,1) volatility, RSI, MACD)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TechnicalFeatures:
    """Technical feature generator operating strictly on already-shifted series."""

    @staticmethod
    def calculate_garch_volatility(
        returns_shifted: pd.Series,
        window: int = 252,
        use_arch: bool = True,
    ) -> pd.Series:
        """Compute rolling 1-step-ahead GARCH(1,1) volatility without leakage.

        Falls back gracefully to 21-day EWMA volatility when ``arch`` is unavailable
        or when GARCH estimation fails to converge.
        """
        if not use_arch:
            return returns_shifted.ewm(span=21, min_periods=21).std()

        try:
            from arch import arch_model  # type: ignore
        except ImportError:
            logger.warning("Package 'arch' not installed; using EWMA(21) volatility fallback.")
            return returns_shifted.ewm(span=21, min_periods=21).std()

        garch_vol = pd.Series(index=returns_shifted.index, dtype=float)
        fallback_count = 0

        for i in range(window, len(returns_shifted)):
            ret_window = returns_shifted.iloc[i - window : i].dropna()
            if len(ret_window) < window * 0.8:
                garch_vol.iloc[i] = np.nan
                continue
            try:
                model = arch_model(ret_window * 100.0, vol="Garch", p=1, q=1, rescale=False)
                res = model.fit(disp="off", show_warning=False)
                forecast = res.forecast(horizon=1, reindex=False)
                garch_vol.iloc[i] = np.sqrt(forecast.variance.values[-1, 0]) / 100.0
            except Exception:
                fallback_count += 1
                garch_vol.iloc[i] = ret_window.ewm(span=21).std().iloc[-1]

        if fallback_count > 0:
            logger.warning(
                "GARCH fell back to EWMA in %d/%d observations.",
                fallback_count,
                len(returns_shifted),
            )
        return garch_vol

    @staticmethod
    def calculate_rsi(prices_shifted: pd.Series, period: int = 14) -> pd.Series:
        """Compute RSI normalized to [-1, 1] from shifted prices."""
        delta = prices_shifted.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)

        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = rsi.fillna(50.0)
        return (rsi - 50.0) / 50.0

    @staticmethod
    def calculate_macd(
        prices_shifted: pd.Series,
        fast: int = 12,
        slow: int = 26,
    ) -> pd.Series:
        """Compute price-normalized MACD line from shifted prices."""
        ema_fast = prices_shifted.ewm(span=fast, adjust=False).mean()
        ema_slow = prices_shifted.ewm(span=slow, adjust=False).mean()
        return (ema_fast - ema_slow) / prices_shifted

    @classmethod
    def create_all_features(
        cls,
        prices_shifted: pd.Series,
        returns_shifted: pd.Series,
        use_garch: bool = True,
        garch_window: int = 252,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
    ) -> pd.DataFrame:
        """Generate GARCH/EWMA volatility, RSI, and MACD on shifted series."""
        features = pd.DataFrame(index=prices_shifted.index)
        features["GARCH_vol"] = cls.calculate_garch_volatility(
            returns_shifted, window=garch_window, use_arch=use_garch
        )
        features["RSI"] = cls.calculate_rsi(prices_shifted, period=rsi_period)
        features["MACD_line"] = cls.calculate_macd(prices_shifted, fast=macd_fast, slow=macd_slow)
        return features
