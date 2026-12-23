"""Base model abstractions supporting point, interval (range), and directional forecasts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    """Standardized forecast container shared across all models and tasks.

    Designed to support:
      1. Point forecasts (``y_pred`` in ``log_returns`` or ``levels``)
      2. Interval / range forecasts (``y_lower``, ``y_upper``, ``confidence_level``)
      3. Directional classification (``direction_pred`` in {-1, 0, +1}, ``prob_up`` in [0, 1])
    """

    model_name: str
    dates: pd.DatetimeIndex | np.ndarray
    y_pred: np.ndarray
    prediction_type: str = "log_returns"
    y_lower: Optional[np.ndarray] = None
    y_upper: Optional[np.ndarray] = None
    confidence_level: Optional[float] = None
    direction_pred: Optional[np.ndarray] = None
    prob_up: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        data: Dict[str, Any] = {
            "ds": pd.to_datetime(self.dates),
            "y_pred": np.asarray(self.y_pred, dtype=float),
            "model": self.model_name,
            "type": self.prediction_type,
        }
        if self.y_lower is not None:
            data["y_lower"] = np.asarray(self.y_lower, dtype=float)
        if self.y_upper is not None:
            data["y_upper"] = np.asarray(self.y_upper, dtype=float)
        if self.direction_pred is not None:
            data["direction_pred"] = np.asarray(self.direction_pred, dtype=int)
        if self.prob_up is not None:
            data["prob_up"] = np.asarray(self.prob_up, dtype=float)
        return pd.DataFrame(data)


class BaseForecaster(ABC):
    """Abstract base class for plug-and-play USD/PEN forecasting models."""

    name: str = "BaseForecaster"
    prediction_type: str = "log_returns"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, target_col: str, exog_cols: Optional[List[str]] = None) -> "BaseForecaster":
        """Fit the model on historical training data."""

    @abstractmethod
    def predict(self, test_df: pd.DataFrame) -> ForecastResult:
        """Produce standardized forecasts (point, and optionally interval/direction)."""


MODEL_REGISTRY: Dict[str, Type[BaseForecaster]] = {}


def register_model(name: str) -> Callable[[Type[BaseForecaster]], Type[BaseForecaster]]:
    """Decorator to register a forecasting model class by name."""

    def decorator(cls: Type[BaseForecaster]) -> Type[BaseForecaster]:
        MODEL_REGISTRY[name] = cls
        cls.name = name
        return cls

    return decorator


def get_model_class(name: str) -> Type[BaseForecaster]:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Model '{name}' not registered. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]


def list_registered_models() -> List[str]:
    return sorted(MODEL_REGISTRY.keys())
