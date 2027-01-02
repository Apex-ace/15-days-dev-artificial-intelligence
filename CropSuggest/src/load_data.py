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
    if (x[["N","P","K","rainfall"]] < 0).any().any():
        raise ValueError("N, P, K and rainfall must be nonnegative.")
    if not x["humidity"].between(0,100).all() or not x["ph"].between(0,14).all():
        raise ValueError("Humidity must be between 0 and 100%; pH between 0 and 14.")
    if (x["temperature"] < -273.15).any():
        raise ValueError("Temperature must be expressed in Celsius and above absolute zero.")
    return x

def load_data(path=DATA):
    frame = pd.read_csv(path)
    if TARGET not in frame:
        raise ValueError("Missing crop label.")
    frame[FEATURES] = validate_inputs(frame)
    if frame[TARGET].isna().any() or not frame[TARGET].map(lambda v: isinstance(v,str) and bool(v.strip())).all():
        raise ValueError("Missing or invalid crop labels.")
    frame[TARGET] = frame[TARGET].str.strip().str.lower()
    if frame.duplicated(subset=FEATURES).any():
        raise ValueError("Duplicate feature rows must be resolved before splitting to avoid leakage.")
    if frame[TARGET].nunique() < 2:
        raise ValueError("At least two crop classes are required.")
    return frame

def select_data(frame):
    return validate_inputs(frame),frame[TARGET]
