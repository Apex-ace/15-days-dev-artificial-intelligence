"""Use the same fitted estimator and interval for manual/CSV predictions."""
import numpy as np
import pandas as pd
from .config import FEATURES,NUMERIC
from .load_data import validate_inputs
from .preprocessing import engineer,DERIVED
from .evaluation import positive_prediction,bands

def predict_batch(model,frame):
    x=validate_inputs(frame)
    p=positive_prediction(model.estimator,x)
    result=frame.copy()
    result[FEATURES]=x
    result[DERIVED]=engineer(x)[DERIVED]
    outside=np.column_stack([(x[f]<model.ranges[f]["min"])|(x[f]>model.ranges[f]["max"]) for f in NUMERIC])
    return result.assign(estimated_price=p,price_band=bands(p,model.band_cutoffs),
        band_low_cutoff=model.band_cutoffs[0],band_middle_cutoff=model.band_cutoffs[1],
        interval_lower=np.maximum(0,p-model.interval_radius),interval_upper=p+model.interval_radius,
        nominal_interval_coverage=model.config.coverage,
        outside_training_range=outside.any(axis=1),
        out_of_range_features=["; ".join(f for f,b in zip(NUMERIC,row) if b) for row in outside])

def predict(model,values):
    if isinstance(values,dict):
        df=pd.DataFrame([values])
    else:
        if len(values)!=len(FEATURES):
            raise ValueError("Provide all 12 property features.")
        df=pd.DataFrame([values],columns=FEATURES)
    return predict_batch(model,df).iloc[0]
