"""Validate training data and new inference rows against one shared schema."""
import numpy as np
import pandas as pd
from .config import DATA_PATH as FILE, FEATURES, INPUTS, FLAGS, TYPES

def validate_inputs(df):
    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValueError("Provide a nonempty table with unique column names.")
    missing = set(INPUTS) - set(df.columns)
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(sorted(missing)))
    x = df[INPUTS].copy()
    x["Type"] = x["Type"].astype("string").str.strip().str.upper()
    if not x["Type"].isin(TYPES).all():
        raise ValueError("Type must be L, M or H.")
    x[FEATURES] = x[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    vals = x[FEATURES].to_numpy()
    if not np.isfinite(vals).all():
        raise ValueError("All five sensor measurements must be finite and present.")
    if (vals[:, :2] <= 0).any() or (vals[:, 2:] < 0).any():
        raise ValueError("Temperatures must be positive Kelvin; speed, torque and wear cannot be negative.")
    return x

def load(path=FILE):
    df = pd.read_csv(path)
    expected = {"UDI", "Product ID", *INPUTS, *FLAGS}
    if expected - set(df):
        raise ValueError("Missing AI4I data fields: " + ", ".join(sorted(expected - set(df))))
    x = validate_inputs(df)
    df[INPUTS] = x
    if df["UDI"].isna().any() or not df["UDI"].is_unique or not df["UDI"].is_monotonic_increasing:
        raise ValueError("UDI must be unique, present and in original increasing order.")
    if not df[FLAGS].isin([0, 1]).all().all():
        raise ValueError("Failure labels must be 0 or 1.")
    return df
