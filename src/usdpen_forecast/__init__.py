"""USD/PEN FX Forecasting framework (UTEC Master's Thesis).

Provides unified data loading, anti-leakage feature engineering (including
Bid-Ask spread exogenous features), model interfaces (point, interval/range,
and directional), Bid-Ask aware FX trading evaluation, and heterogeneous
ensembling.
"""

__version__ = "0.2.0"

from usdpen_forecast.config import ExperimentConfig, load_config

__all__ = ["ExperimentConfig", "load_config", "__version__"]
