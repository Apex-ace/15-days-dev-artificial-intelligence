"""Predict a single example with a fitted model."""

import pandas as pd
import numpy as np

from .load_data import FEATURES


def predict(model, values):
    """Attach the training column names to one row of measurements."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
        raise ValueError(f"Expected {len(FEATURES)} finite numeric features.")
    sample = pd.DataFrame([values], columns=FEATURES)
    return model.predict(sample)[0]
