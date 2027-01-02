"""Positive signed scores indicate observations beyond the fitted cutoff."""

import pandas as pd
import numpy as np
from .data_loader import FEATURES
from .preprocessing import sensors


def score(model, df, threshold=0.0):
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")
    values = -model.decision_function(sensors(df))
    return df.assign(score=values, flag=values > threshold)


def inspect(model, values, threshold=0.0):
    x = np.asarray(values, dtype=float)
    if x.shape != (5,) or not np.isfinite(x).all() or (x < 0).any() or min(x[:2]) <= 0:
        raise ValueError(
            "Use five finite, nonnegative readings and positive Kelvin temperatures."
        )
    return score(model, pd.DataFrame([x], columns=FEATURES), threshold=threshold)
