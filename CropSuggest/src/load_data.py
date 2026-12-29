"""Load the local CropSuggest table. No downloads are needed."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET = "label"


def load_data(path=DATA):
    """Read a fresh table and check the fields used by the model."""
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("The dataset has no rows.")
    return frame


def select_data(frame):
    """Select predictors in the same order used at prediction time."""
    return frame[FEATURES], frame[TARGET]
