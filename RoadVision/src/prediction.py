"""Shared classification and ranked scores for every inference path."""
from dataclasses import dataclass
import numpy as np
from .features import extract
from .config import CLASS_IDS,NAMES,Config
from .evaluation import review_flags

@dataclass
class SignModel:
    weights:dict
    estimator:object
    name:str
    mixture:float
    use_shape:bool
    config:Config

def score_features(model,emb,prior,shape):
    if model.estimator is None or model.mixture==0:
        return prior
    x=np.concatenate([emb,shape],axis=1) if model.use_shape else emb
    p=model.estimator.predict_proba(x)
    if list(model.estimator.classes_)!=list(range(len(NAMES))):
        raise ValueError("Classifier class order mismatch.")
    return model.mixture*p+(1-model.mixture)*prior

def scores(model,images):
    a=np.asarray(images)
    if a.ndim==3:
        a=a[None]
    return score_features(model,*extract(a,model.weights,model.config.batch))

def predict_batch(model,images,top_k=3):
    a=np.asarray(images)
    if a.ndim==3:
        a=a[None]
    if not 1<=top_k<=len(NAMES):
        raise ValueError("Invalid number of classes requested.")
    p=scores(model,a)
    flags=review_flags(p,a,model.config)
    result=[]
    for row,flag in zip(p,flags):
        order=np.argsort(-row,kind="stable")[:top_k]
        result.append({"predicted_class_id":int(CLASS_IDS[order[0]]),"predicted_label":NAMES[order[0]],
                       "score":float(row[order[0]]),"review_required":bool(flag),
                       "top_predictions":[{"class_id":int(CLASS_IDS[i]),"label":NAMES[i],"score":float(row[i])} for i in order]})
    return result
