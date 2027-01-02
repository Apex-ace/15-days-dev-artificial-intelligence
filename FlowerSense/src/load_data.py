"""Load the local FlowerSense table. No downloads are needed."""
from pathlib import Path

import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
TARGET = "species"


def load_data(path=DATA):
    """Read a fresh table and check the fields used by the model."""
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("The dataset has no rows.")
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Features must be finite numbers.")
    if frame[TARGET].isna().any():
        raise ValueError("Missing target values.")
    frame[TARGET] = frame[TARGET].astype(str).str.strip()
    if frame[TARGET].eq("").any() or frame[TARGET].nunique() < 2:
        raise ValueError("At least two nonempty class labels are required.")
    return frame


def select_data(frame):
    """Select predictors in the same order used at prediction time."""
    return frame[FEATURES], frame[TARGET]
