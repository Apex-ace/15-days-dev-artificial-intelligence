"""Validation-only temperature scaling and selective classification.
Empirical acceptance metrics are not safety guarantees or OOD detection.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp

def validate_probabilities(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[0]==0 or p.shape[1]<2 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-4):
        raise ValueError("Invalid probability matrix")
    return p

def calibrated_probabilities(p,temperature):
    if not np.isfinite(temperature) or temperature<=0:raise ValueError("Temperature must be positive")
    p=validate_probabilities(p)
    return softmax(np.log(np.clip(p,1e-12,1))/temperature,axis=1)

def fit_policy(p,y,max_error=.05,min_accepted=20):
    p=validate_probabilities(p);y=np.asarray(y)
    if y.shape!=(len(p),) or not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>=p.shape[1]).any() or not 0<=max_error<1 or min_accepted<1:
        raise ValueError("Invalid calibration labels or policy")
    logp=np.log(np.clip(p,1e-12,1))
    def loss(log_temperature):
        logits=logp/np.exp(log_temperature)
        return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]))
    result=minimize_scalar(loss,bounds=(-3,3),method="bounded")
    t=float(np.exp(result.x));probs=calibrated_probabilities(p,t);confidence=probs.max(axis=1)
    correct=probs.argmax(axis=1)==y
    choices=[]
    for threshold in np.unique(confidence):
        take=confidence>=threshold;n=int(take.sum())
        error=float(1-correct[take].mean())
        if n>=min_accepted and error<=max_error+1e-12:choices.append((n,float(threshold),error))
    if choices:
        n,threshold,error=max(choices,key=lambda v:(v[0],v[1]))
    else:n,threshold,error=0,None,None
    return {"temperature":t,"threshold":threshold,"validation_rows":len(y),"validation_accepted":n,
            "validation_accepted_error":error,"target_max_error":max_error,"minimum_accepted":min_accepted}

def policy_predict(p,policy):
    z=calibrated_probabilities(p,policy["temperature"])
    threshold=policy["threshold"]
    accepted=(z.max(axis=1)>=threshold) if threshold is not None else np.zeros(len(z),dtype=bool)
    return z,accepted

def evaluate_policy(p,y,policy):
    z,accepted=policy_predict(p,policy)
    return {"rows":len(z),"coverage":float(accepted.mean()),"accepted_accuracy":float((z.argmax(axis=1)[accepted]==np.asarray(y)[accepted]).mean()) if accepted.any() else None}

def run_calibration(max_error=.05,min_accepted=20):
    from .data_loader import load,MODEL,LABELS
    from .prediction import restore
    from .preprocessing import normalize
    x,y,s=load();model=restore()
    def probs(i):
        values=x[s==i]
        return np.concatenate([model(normalize(values[j:j+128]),training=False).numpy() for j in range(0,len(values),128)])
    policy=fit_policy(probs(1),y[s==1],max_error,min_accepted)
    return {**policy,"test":evaluate_policy(probs(2),y[s==2],policy),"class_ids":list(LABELS),
            "model_sha256":hashlib.sha256(MODEL.read_bytes()).hexdigest(),"note":"Validation-selected empirical error; not guaranteed on future images."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-error",type=float,default=.05);p.add_argument("--min-accepted",type=int,default=20);p.add_argument("--output",type=Path,default=Path("models/selective_policy.json"))
    a=p.parse_args();result=run_calibration(a.max_error,a.min_accepted);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
