"""Dataset loader with optional Bid-Ask quote validation and temporal splitting."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import pandas as pd

from usdpen_forecast.config import DataConfig

logger = logging.getLogger(__name__)

# Accepted column aliases if the raw CSV uses slightly different Bid/Ask names
BID_ALIASES = ("PEN_BID", "BID", "Bid", "bid", "USD_PEN_BID", "Compra", "COMPRA")
ASK_ALIASES = ("PEN_ASK", "ASK", "Ask", "ask", "USD_PEN_ASK", "Venta", "VENTA")


def _resolve_quote_column(df: pd.DataFrame, preferred: str, aliases: tuple[str, ...]) -> Optional[str]:
    if preferred in df.columns:
        return preferred
    for alias in aliases:
        if alias in df.columns:
            return alias
    return None


def has_bid_ask_columns(
    df: pd.DataFrame,
    bid_col: str = "PEN_BID",
    ask_col: str = "PEN_ASK",
) -> bool:
    """Return True if both Bid and Ask quote columns are present and non-null."""
    return (
        bid_col in df.columns
        and ask_col in df.columns
        and df[bid_col].notna().any()
        and df[ask_col].notna().any()
    )


def attach_synthetic_bid_ask(
    df: pd.DataFrame,
    spread_bps: float,
    mid_col: str = "PEN",
    bid_col: str = "PEN_BID",
    ask_col: str = "PEN_ASK",
    overwrite: bool = False,
) -> pd.DataFrame:
    """Attach symmetric synthetic Bid/Ask quotes around a mid price.

    Useful for spread sensitivity analysis (e.g., 5, 10, 20 bps) when historical
    Bid-Ask quotes are not yet included in DATA.csv.

    Formula:
        half_spread = (spread_bps / 10_000) / 2
        bid = mid * (1 - half_spread)
        ask = mid * (1 + half_spread)
    """
    if spread_bps < 0:
        raise ValueError(f"spread_bps must be >= 0, got {spread_bps}")
    if mid_col not in df.columns:
        raise KeyError(f"Mid price column '{mid_col}' not found in DataFrame")

    out = df.copy()
    if not overwrite and has_bid_ask_columns(out, bid_col=bid_col, ask_col=ask_col):
        return out

    half_rel = (spread_bps / 10_000.0) / 2.0
    out[bid_col] = out[mid_col] * (1.0 - half_rel)
    out[ask_col] = out[mid_col] * (1.0 + half_rel)
    out.attrs["bid_ask_source"] = f"synthetic_{spread_bps}bps"
    return out


def load_fx_dataset(
    csv_path: str | Path,
    data_cfg: Optional[DataConfig] = None,
    set_date_index: bool = False,
) -> pd.DataFrame:
    """Load and validate the USD/PEN dataset.

    Supports both legacy datasets (with only ``PEN`` mid/close) and enhanced
    datasets containing Bid-Ask quotes (``PEN_BID`` / ``PEN_ASK`` or common aliases).
    """
    cfg = data_cfg or DataConfig()
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    if cfg.date_col not in df.columns:
        raise KeyError(f"Date column '{cfg.date_col}' not found. Available: {list(df.columns)}")

    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], dayfirst=cfg.dayfirst, format="mixed")
    df = df.sort_values(cfg.date_col).drop_duplicates(subset=[cfg.date_col]).reset_index(drop=True)

    # Normalize Bid/Ask column names if aliases are present
    found_bid = _resolve_quote_column(df, cfg.bid_col, BID_ALIASES)
    found_ask = _resolve_quote_column(df, cfg.ask_col, ASK_ALIASES)
    if found_bid and found_bid != cfg.bid_col:
        df[cfg.bid_col] = df[found_bid]
    if found_ask and found_ask != cfg.ask_col:
        df[cfg.ask_col] = df[found_ask]

    if has_bid_ask_columns(df, cfg.bid_col, cfg.ask_col):
        invalid_quotes = (df[cfg.ask_col] < df[cfg.bid_col]).sum()
        if invalid_quotes > 0:
            raise ValueError(
                f"Found {invalid_quotes} rows where {cfg.ask_col} < {cfg.bid_col} (crossed market)."
            )
        # If target mid column is missing, derive it from Bid/Ask midpoint
        if cfg.target_col not in df.columns:
            df[cfg.target_col] = 0.5 * (df[cfg.bid_col] + df[cfg.ask_col])
        df.attrs["bid_ask_source"] = "observed"
        logger.info("Loaded observed Bid-Ask columns (%s, %s).", cfg.bid_col, cfg.ask_col)
    else:
        df.attrs["bid_ask_source"] = "none"

    if cfg.target_col not in df.columns:
        raise KeyError(f"Target column '{cfg.target_col}' not found in dataset.")

    df["PEN_log_ret"] = np.log(df[cfg.target_col] / df[cfg.target_col].shift(1))

    if set_date_index:
        df = df.set_index(cfg.date_col)

    return df


def split_train_holdout(
    df: pd.DataFrame,
    n_holdout: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/holdout split keeping the last ``n_holdout`` rows as holdout."""
    if n_holdout <= 0 or n_holdout >= len(df):
        raise ValueError(f"n_holdout ({n_holdout}) must be in (0, {len(df)}).")
    split_idx = len(df) - n_holdout
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def walk_forward_splits(
    n_obs: int,
    min_train_size: int = 252,
    step_size: int = 21,
) -> Iterator[Tuple[slice, slice]]:
    """Yield expanding-window ``(train_slice, val_slice)`` pairs without leakage."""
    if min_train_size >= n_obs:
        raise ValueError(f"min_train_size ({min_train_size}) must be < n_obs ({n_obs}).")
    for train_end in range(min_train_size, n_obs, step_size):
        val_end = min(train_end + step_size, n_obs)
        yield slice(0, train_end), slice(train_end, val_end)
