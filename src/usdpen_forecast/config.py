"""Centralized configuration dataclasses loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class PathsConfig:
    """Project directory and file paths (relative to repo root or absolute)."""

    data_file: Path = Path("data/raw/DATA.csv")
    predictions_dir: Path = Path("outputs/predictions")
    oof_dir: Path = Path("outputs/oof_predictions")
    figures_dir: Path = Path("outputs/figures")
    tables_dir: Path = Path("outputs/tables")

    def resolve(self, base_dir: Path) -> "PathsConfig":
        """Resolve relative paths against a base project directory."""
        return PathsConfig(
            data_file=(base_dir / self.data_file) if not self.data_file.is_absolute() else self.data_file,
            predictions_dir=(base_dir / self.predictions_dir) if not self.predictions_dir.is_absolute() else self.predictions_dir,
            oof_dir=(base_dir / self.oof_dir) if not self.oof_dir.is_absolute() else self.oof_dir,
            figures_dir=(base_dir / self.figures_dir) if not self.figures_dir.is_absolute() else self.figures_dir,
            tables_dir=(base_dir / self.tables_dir) if not self.tables_dir.is_absolute() else self.tables_dir,
        )


@dataclass
class DataConfig:
    """Dataset schema configuration, including optional Bid-Ask columns."""

    date_col: str = "Dates"
    dayfirst: bool = True
    target_col: str = "PEN"
    bid_col: str = "PEN_BID"
    ask_col: str = "PEN_ASK"
    macro_return_cols: List[str] = field(default_factory=lambda: ["MXN", "CLP", "COBRE", "MXPE"])
    macro_diff_cols: List[str] = field(
        default_factory=lambda: ["UST10Y", "DXY", "CPI", "RESERV", "T_TRADE", "Tasa_cds"]
    )


@dataclass
class FeaturesConfig:
    """Feature engineering parameters (technical + Bid-Ask exogenous)."""

    use_garch: bool = True
    garch_window: int = 252
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    use_bid_ask_exog: bool = True
    bid_ask_ma_windows: List[int] = field(default_factory=lambda: [5, 21])
    bid_ask_zscore_window: int = 21


@dataclass
class TradingConfig:
    """Bid-Ask aware FX trading simulation parameters."""

    initial_capital_pen: float = 100_000.0
    fallback_spread_bps: float = 10.0
    min_edge_over_spread: float = 0.0
    allow_short: bool = False
    annualization_days: int = 252


@dataclass
class ForecastModesConfig:
    """Switches for point, interval/range, and directional forecasting."""

    point: bool = True
    interval_enabled: bool = False
    interval_confidence_level: float = 0.80
    direction_enabled: bool = False
    direction_neutral_threshold: float = 0.0


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    forecast_modes: ForecastModesConfig = field(default_factory=ForecastModesConfig)
    horizon: int = 1
    n_holdout: int = 60
    min_train_size: int = 252
    step_size: int = 21
    random_state: int = 42
    selected_models: List[str] = field(
        default_factory=lambda: ["TimesFM", "CatBoost", "ARX", "NBEATSx", "MOIRAI"]
    )


def load_config(config_path: Optional[str | Path] = None, base_dir: Optional[Path] = None) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Args:
        config_path: Path to YAML config. If None, uses default dataclass values.
        base_dir: Optional repository root used to resolve relative paths.
    """
    if config_path is None:
        cfg = ExperimentConfig()
        return cfg

    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    paths_raw = raw.get("paths", {})
    paths = PathsConfig(
        data_file=Path(paths_raw.get("data_file", "data/raw/DATA.csv")),
        predictions_dir=Path(paths_raw.get("predictions_dir", "outputs/predictions")),
        oof_dir=Path(paths_raw.get("oof_dir", "outputs/oof_predictions")),
        figures_dir=Path(paths_raw.get("figures_dir", "outputs/figures")),
        tables_dir=Path(paths_raw.get("tables_dir", "outputs/tables")),
    )
    if base_dir is not None:
        paths = paths.resolve(Path(base_dir))

    data_raw = raw.get("data", {})
    data = DataConfig(
        date_col=data_raw.get("date_col", "Dates"),
        dayfirst=bool(data_raw.get("dayfirst", True)),
        target_col=data_raw.get("target_col", "PEN"),
        bid_col=data_raw.get("bid_col", "PEN_BID"),
        ask_col=data_raw.get("ask_col", "PEN_ASK"),
        macro_return_cols=list(data_raw.get("macro_return_cols", ["MXN", "CLP", "COBRE", "MXPE"])),
        macro_diff_cols=list(
            data_raw.get("macro_diff_cols", ["UST10Y", "DXY", "CPI", "RESERV", "T_TRADE", "Tasa_cds"])
        ),
    )

    feat_raw = raw.get("features", {})
    features = FeaturesConfig(
        use_garch=bool(feat_raw.get("use_garch", True)),
        garch_window=int(feat_raw.get("garch_window", 252)),
        rsi_period=int(feat_raw.get("rsi_period", 14)),
        macd_fast=int(feat_raw.get("macd_fast", 12)),
        macd_slow=int(feat_raw.get("macd_slow", 26)),
        use_bid_ask_exog=bool(feat_raw.get("use_bid_ask_exog", True)),
        bid_ask_ma_windows=list(feat_raw.get("bid_ask_ma_windows", [5, 21])),
        bid_ask_zscore_window=int(feat_raw.get("bid_ask_zscore_window", 21)),
    )

    trading_raw = raw.get("trading", {})
    trading = TradingConfig(
        initial_capital_pen=float(trading_raw.get("initial_capital_pen", 100_000.0)),
        fallback_spread_bps=float(trading_raw.get("fallback_spread_bps", 10.0)),
        min_edge_over_spread=float(trading_raw.get("min_edge_over_spread", 0.0)),
        allow_short=bool(trading_raw.get("allow_short", False)),
        annualization_days=int(trading_raw.get("annualization_days", 252)),
    )

    modes_raw = raw.get("forecast_modes", {})
    interval_raw = modes_raw.get("interval", {}) or {}
    direction_raw = modes_raw.get("direction", {}) or {}
    forecast_modes = ForecastModesConfig(
        point=bool(modes_raw.get("point", True)),
        interval_enabled=bool(interval_raw.get("enabled", False)),
        interval_confidence_level=float(interval_raw.get("confidence_level", 0.80)),
        direction_enabled=bool(direction_raw.get("enabled", False)),
        direction_neutral_threshold=float(direction_raw.get("neutral_threshold", 0.0)),
    )

    exp_raw = raw.get("experiment", {})
    return ExperimentConfig(
        paths=paths,
        data=data,
        features=features,
        trading=trading,
        forecast_modes=forecast_modes,
        horizon=int(exp_raw.get("horizon", 1)),
        n_holdout=int(exp_raw.get("n_holdout", 60)),
        min_train_size=int(exp_raw.get("min_train_size", 252)),
        step_size=int(exp_raw.get("step_size", 21)),
        random_state=int(exp_raw.get("random_state", 42)),
        selected_models=list(
            exp_raw.get("selected_models", ["TimesFM", "CatBoost", "ARX", "NBEATSx", "MOIRAI"])
        ),
    )
