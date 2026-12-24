"""Loading datasets written by ``cachepilot-ml dataset`` (needs the ``ml`` dependencies)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

META_COLUMNS = ("index", "key", "split", "label")
_SPLITS = {"train", "val", "test"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a dataset CSV and validate its structure."""
    df = pd.read_csv(path, dtype={"key": str})
    missing = {"split", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s): {sorted(missing)}")
    if not set(df["split"].unique()) <= _SPLITS:
        raise ValueError(f"{path}: unexpected split values")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"{path}: labels must be 0 or 1")
    if not feature_names(df):
        raise ValueError(f"{path}: no feature columns")
    return df


def feature_names(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def split_xy(df: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of one split, in chronological order."""
    part = df[df["split"] == split]
    return part[feature_names(df)].to_numpy(dtype=float), part["label"].to_numpy(dtype=int)
