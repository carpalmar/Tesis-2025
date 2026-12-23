"""Unified model interfaces, registry, ARX baseline, and NeuralForecast formatter."""

from usdpen_forecast.models.arx import ARXForecaster
from usdpen_forecast.models.base import (
    MODEL_REGISTRY,
    BaseForecaster,
    ForecastResult,
    get_model_class,
    list_registered_models,
    register_model,
)
from usdpen_forecast.models.neural_formatter import NeuralForecastFormatter

__all__ = [
    "ARXForecaster",
    "BaseForecaster",
    "ForecastResult",
    "MODEL_REGISTRY",
    "NeuralForecastFormatter",
    "get_model_class",
    "list_registered_models",
    "register_model",
]
