"""Feature engineering and chronological partitioning."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import Config, FEATURES, DERIVED, MODEL_INPUTS, TARGET, TYPES
from .data_loader import validate_inputs

def sensors(df):
    return validate_inputs(df)

def features(df):
    x = validate_inputs(df)
    x[DERIVED[0]] = x[FEATURES[1]] - x[FEATURES[0]]
    x[DERIVED[1]] = x[FEATURES[2]] * (2 * np.pi / 60) * x[FEATURES[3]]
    x[DERIVED[2]] = x[FEATURES[4]] * x[FEATURES[3]]
    if not np.isfinite(x[FEATURES + DERIVED].to_numpy()).all():
        raise ValueError("Derived features overflowed; check input units.")
    return x[MODEL_INPUTS]

def transformer():
    return ColumnTransformer([
        ("numeric", StandardScaler(), FEATURES + DERIVED),
        ("type", OneHotEncoder(categories=[list(TYPES)], handle_unknown="error", sparse_output=False), ["Type"]),
    ])

def split(df, config=Config()):
    a = int(len(df) * config.train_fraction)
    b = a + int(len(df) * config.validation_fraction)
    parts = (df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy())
    for name, part in zip(("train", "validation", "test"), parts):
        if len(part) < 2 or part[TARGET].nunique() != 2:
            raise ValueError(f"{name} partition must contain both labeled classes.")
    return parts
