"""Infer scores from a local training run."""

import numpy as np
from .data_loader import MODEL, NAMES
from .preprocessing import normalize


def restore():
    from tensorflow.keras.models import load_model

    return load_model(MODEL, compile=False, safe_mode=True)


def scores(model, x):
    x = np.asarray(x)
    if x.shape != (32, 32, 3):
        raise ValueError("Expected one 32x32 RGB frame.")
    values = np.asarray(model(normalize(x[None]), training=False).numpy()[0])
    if values.shape != (len(NAMES),) or not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-4):
        raise ValueError("Model output does not match the configured class probabilities.")
    return values


def top_predictions(model, x, top_k=3):
    if not isinstance(top_k, int) or not 1 <= top_k <= len(NAMES):
        raise ValueError("Invalid top_k.")
    values = scores(model, x)
    return [(NAMES[i], float(values[i])) for i in np.argsort(-values, kind="stable")[:top_k]]
