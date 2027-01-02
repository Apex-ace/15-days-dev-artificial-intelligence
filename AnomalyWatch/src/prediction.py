"""Identical prediction path for CLI, dashboard, notebook and batch inference."""
import numpy as np
import pandas as pd
from .config import FEATURES, INPUTS, DERIVED
from .preprocessing import features

def score(model, df):
    x = features(df)
    failure = model.classifier.predict_proba(x)[:, 1]
    anomaly = -model.anomaly.score_samples(x)
    fail_flag = failure >= model.failure_threshold
    anomaly_flag = anomaly > model.anomaly_threshold
    flags = np.column_stack([(x[f] < model.reference_ranges[f]["min"]) |
                             (x[f] > model.reference_ranges[f]["max"]) for f in FEATURES])
    out = df.copy()
    out[INPUTS + DERIVED] = x
    return out.assign(
        failure_score=failure, failure_threshold=model.failure_threshold,
        failure_flag=fail_flag, anomaly_score=anomaly, anomaly_threshold=model.anomaly_threshold,
        anomaly_flag=anomaly_flag,
        review_flag=fail_flag | anomaly_flag,
        status=np.select([fail_flag & anomaly_flag, fail_flag, anomaly_flag],
                         ["Failure risk + anomaly", "Failure risk", "Unusual reading"],
                         default="No alert"),
        outside_training_range=flags.any(axis=1),
        out_of_range_sensors=["; ".join(f for f, bad in zip(FEATURES, row) if bad) for row in flags],
    )

def inspect(model, values, product_type):
    if len(values) != len(FEATURES):
        raise ValueError("Provide exactly five sensor measurements.")
    return score(model, pd.DataFrame([[product_type, *values]], columns=INPUTS))
