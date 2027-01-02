"""One schema for training, single-input and CSV inference."""
import numpy as np
import pandas as pd
from .config import DATA, FEATURES, TARGET

def validate_inputs(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Provide a nonempty table with unique column names.")
    missing = set(FEATURES)-set(frame)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    try:
        x = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError("Every feature must be numeric.") from error
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing, NaN or infinite measurements are not allowed.")
    if (x <= 0).any().any():
        raise ValueError("All four flower measurements must be strictly positive centimetres.")
    return x

def load_data(path=DATA):
    frame = pd.read_csv(path)
    if TARGET not in frame:
        raise ValueError("Missing species label.")
    frame[FEATURES] = validate_inputs(frame)
    if frame[TARGET].isna().any() or not frame[TARGET].map(lambda v: isinstance(v,str) and bool(v.strip())).all():
        raise ValueError("Missing or invalid species labels.")
    frame[TARGET] = frame[TARGET].str.strip()
    # Protect both holdout and cross-validation from duplicate measurement leakage.
    if (frame.groupby(FEATURES)[TARGET].nunique() > 1).any():
        raise ValueError("Identical measurements with conflicting species labels require review.")
    frame = frame.drop_duplicates(subset=FEATURES, keep="first").copy()
    if frame[TARGET].nunique() < 2:
        raise ValueError("At least two species classes are required.")
    return frame

def select_data(frame):
    return validate_inputs(frame),frame[TARGET]
