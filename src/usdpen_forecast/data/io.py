"""Unified prediction export, OOF persistence, and checkpoint management."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def export_model_predictions(
    dates: Sequence[Any],
    y_pred: Sequence[float],
    model_name: str,
    prediction_type: str = "log_returns",
    output_dir: str | Path = "outputs/predictions",
    y_lower: Optional[Sequence[float]] = None,
    y_upper: Optional[Sequence[float]] = None,
    prob_up: Optional[Sequence[float]] = None,
    direction_pred: Optional[Sequence[int]] = None,
) -> Path:
    """Save holdout predictions in a standardized CSV format.

    Supports point forecasts as well as optional interval bounds (``y_lower``,
    ``y_upper``) and directional classification outputs (``prob_up``, ``direction_pred``)
    for medium-term thesis extensions.
    """
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / f"pred_{model_name}.csv"

    payload: Dict[str, Any] = {
        "ds": pd.to_datetime(dates),
        "y_pred": np.asarray(y_pred, dtype=float),
        "model": model_name,
        "type": prediction_type,
    }
    if y_lower is not None:
        payload["y_lower"] = np.asarray(y_lower, dtype=float)
    if y_upper is not None:
        payload["y_upper"] = np.asarray(y_upper, dtype=float)
    if prob_up is not None:
        payload["prob_up"] = np.asarray(prob_up, dtype=float)
    if direction_pred is not None:
        payload["direction_pred"] = np.asarray(direction_pred, dtype=int)

    df_export = pd.DataFrame(payload)
    df_export.to_csv(csv_path, index=False)
    logger.info("Saved %d holdout predictions for %s to %s", len(df_export), model_name, csv_path)
    return csv_path


def save_oof_predictions(
    predictions: Sequence[float],
    dates: Sequence[Any],
    actuals: Sequence[float],
    model_name: str,
    prediction_type: str = "log_returns",
    metadata: Optional[Dict[str, Any]] = None,
    output_dir: str | Path = "outputs/oof_predictions",
) -> Path:
    """Save Out-of-Fold (OOF) predictions and JSON metadata for meta-learner training."""
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / f"train_oof_{model_name}.csv"

    df_oof = pd.DataFrame(
        {
            "ds": pd.to_datetime(dates),
            "y_pred": np.asarray(predictions, dtype=float),
            "y_real": np.asarray(actuals, dtype=float),
            "model": model_name,
            "type": prediction_type,
        }
    )
    df_oof.to_csv(csv_path, index=False)

    if metadata is not None:
        meta_path = save_dir / f"train_oof_{model_name}_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)

    logger.info("Saved %d OOF predictions for %s to %s", len(df_oof), model_name, csv_path)
    return csv_path


def load_model_predictions(
    model_names: Sequence[str],
    predictions_dir: str | Path = "outputs/predictions",
) -> Dict[str, pd.DataFrame]:
    """Load holdout prediction CSVs for a list of models."""
    pred_dir = Path(predictions_dir)
    loaded: Dict[str, pd.DataFrame] = {}
    for name in model_names:
        path = pred_dir / f"pred_{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["ds"] = pd.to_datetime(df["ds"])
            loaded[name] = df.sort_values("ds").reset_index(drop=True)
        else:
            logger.warning("Holdout prediction file not found: %s", path)
    return loaded


def load_oof_predictions(
    model_names: Sequence[str],
    oof_dir: str | Path = "outputs/oof_predictions",
) -> Dict[str, pd.DataFrame]:
    """Load Out-of-Fold prediction CSVs for a list of models."""
    base = Path(oof_dir)
    loaded: Dict[str, pd.DataFrame] = {}
    for name in model_names:
        path = base / f"train_oof_{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["ds"] = pd.to_datetime(df["ds"])
            loaded[name] = df.sort_values("ds").reset_index(drop=True)
        else:
            logger.warning("OOF prediction file not found: %s", path)
    return loaded


class CheckpointManager:
    """Lightweight JSON checkpoint manager for long-running tuning/training runs."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, state: Dict[str, Any]) -> Path:
        path = self.checkpoint_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
        return path

    def load(self, name: str) -> Optional[Dict[str, Any]]:
        path = self.checkpoint_dir / f"{name}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def exists(self, name: str) -> bool:
        return (self.checkpoint_dir / f"{name}.json").exists()
