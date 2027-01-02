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


def predict_with_confidence(model, values):
    label = predict(model, values)
    sample = pd.DataFrame([values], columns=FEATURES, dtype=float)
    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities[list(model.classes_).index(label)])
    return label, confidence
