"""Shared ranking, input validation and range checks for every prediction route."""
import numpy as np
import pandas as pd
from .config import FEATURES

def predict_batch(model, frame, top_k=3):
    from .load_data import validate_inputs
    x=validate_inputs(frame)
    if not 1 <= top_k <= len(model.estimator.classes_):
        raise ValueError("Invalid number of species to rank.")
    scores=model.estimator.predict_proba(x)
    order=np.argsort(-scores,axis=1,kind="stable")[:,:top_k]
    labels=model.estimator.classes_
    result=frame.copy()
    result[FEATURES]=x
    from .preprocessing import engineer
    from .config import DERIVED
    result[DERIVED]=engineer(x)[DERIVED]
    # Always rank by the probability output so the top recommendation and score agree.
    for rank in range(top_k):
        result[f"species_{rank+1}"]=labels[order[:,rank]]
        result[f"score_{rank+1}"]=scores[np.arange(len(x)),order[:,rank]]
    outside=np.column_stack([(x[f]<model.ranges[f]["min"])|(x[f]>model.ranges[f]["max"]) for f in FEATURES])
    result["outside_training_range"]=outside.any(axis=1)
    result["out_of_range_features"]=["; ".join(f for f,b in zip(FEATURES,row) if b) for row in outside]
    result["low_model_score"]=result["score_1"]<model.config.low_score
    result["review_required"]=result["outside_training_range"]|result["low_model_score"]
    return result

def predict(model, values, top_k=3):
    if isinstance(values,dict):
        frame=pd.DataFrame([values])
    else:
        if len(values)!=len(FEATURES):
            raise ValueError("Exactly four values are required.")
        frame=pd.DataFrame([values],columns=FEATURES)
    return predict_batch(model,frame,top_k).iloc[0]
