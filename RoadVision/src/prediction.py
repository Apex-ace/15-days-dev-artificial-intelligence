"""Infer scores from a local training run."""

import numpy as np
import json,hashlib
from .data_loader import MODEL, NAMES, LABELS
from .preprocessing import normalize


def restore():
    from tensorflow.keras.models import load_model

    manifest=MODEL.with_suffix(".manifest.json")
    if manifest.exists():
        info=json.loads(manifest.read_text())
        if info["class_ids"]!=list(LABELS) or info["class_names"]!=NAMES:
            raise ValueError("Model class mapping does not match the current dataset.")
        if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=info["model_sha256"]:
            raise ValueError("Model checksum mismatch.")
    model=load_model(MODEL, compile=False, safe_mode=True)
    if model.output_shape[-1]!=len(NAMES):
        raise ValueError("Model class count mismatch.")
    return model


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
