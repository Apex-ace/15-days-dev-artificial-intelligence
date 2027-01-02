"""Training-only model selection, disjoint calibration and prediction sets.
A conformal set has marginal coverage under exchangeability, not per-row certainty.
"""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score
from .load_data import load_data, select_data, DATA, FEATURES
from .splitting import holdout, folds, groups_for
from .experiment import candidates
from .artifact import save_artifact, load_artifact, sample_frame

def cutoff(scores, alpha):
    if not 0 < alpha < 1 or len(scores)==0:
        raise ValueError("alpha must be in (0,1) with calibration data")
    rank=math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[rank-1]) if rank<=len(scores) else 1.0

def prediction_sets(probabilities, classes, q):
    return [[str(c) for c,p in zip(classes,row) if 1-p<=q+1e-12] for row in probabilities]

def train(alpha=.1,seed=42):
    X,y=select_data(load_data())
    dev,test,yd,yt=holdout(X,y,.2,seed,True)
    fit,cal,yf,yc=holdout(dev,yd,.25,seed+1,True)
    cv=folds(fit,yf,True,seed)
    models=candidates(seed)
    cv_scores={name:float(cross_val_score(model,fit,yf,cv=cv,scoring="f1_macro",error_score="raise").mean()) for name,model in models.items()}
    winner=max(cv_scores,key=cv_scores.get)
    model=models[winner].fit(fit,yf)
    classes=list(model.classes_)
    cp=model.predict_proba(cal)
    scores=1-cp[np.arange(len(cal)),[classes.index(c) for c in yc]]
    q=cutoff(scores,alpha)
    probs=model.predict_proba(test)
    sets=prediction_sets(probs,classes,q)
    predictions=model.predict(test)
    report={"kind":"split_conformal_classifier","alpha":alpha,"cutoff":q,"selected_model":winner,"cv_macro_f1":cv_scores,
            "seed":seed,"rows":{"fit":len(fit),"calibration":len(cal),"test":len(test)},
            "test":{"accuracy":float(accuracy_score(yt,predictions)),"macro_f1":float(f1_score(yt,predictions,average="macro")),
                    "set_coverage":float(np.mean([str(y) in s for y,s in zip(yt,sets)])),
                    "mean_set_size":float(np.mean(list(map(len,sets)))),"singleton_rate":float(np.mean([len(s)==1 for s in sets]))},
            "training_ranges":{c:[float(fit[c].min()),float(fit[c].max())] for c in FEATURES}}
    assert not set(groups_for(fit))&set(groups_for(cal)) and not set(groups_for(dev))&set(groups_for(test))
    return model,report

def predict(model,report,items,top_k=3):
    if report.get("kind")!="split_conformal_classifier": raise ValueError("Train a conformal classifier first")
    if not isinstance(items,list) or not items or top_k<1: raise ValueError("Provide a nonempty list of feature objects and positive top_k")
    results=[]
    for number,values in enumerate(items):
        try:
            frame=sample_frame(values,FEATURES)
            row=frame.iloc[0]
            if min(row.N,row.P,row.K,row.rainfall)<0 or not 0<=row.humidity<=100 or not 0<=row.ph<=14: raise ValueError("Invalid soil or weather measurements")
            probs=model.predict_proba(frame)[0]
            labels=prediction_sets([probs],model.classes_,report["cutoff"])[0]
            outside=[c for c,(lo,hi) in report["training_ranges"].items() if not lo<=row[c]<=hi]
            indices=np.argsort(-probs,kind="stable")[:top_k]
            results.append({"row":number,"status":"review" if outside or len(labels)!=1 else "candidate",
                            "prediction_set":labels,"top_candidates":[{"label":str(model.classes_[i]),"model_probability":float(probs[i])} for i in indices],
                            "outside_training_range":outside})
        except (ValueError,TypeError,KeyError) as e:
            results.append({"row":number,"status":"invalid","error":str(e)})
    return results

def main():
    p=argparse.ArgumentParser(description="Uncertainty-aware classification and scenario comparison")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("train");a.add_argument("--output",default="models/conformal");a.add_argument("--alpha",type=float,default=.1);a.add_argument("--seed",type=int,default=42)
    b=sub.add_parser("predict");b.add_argument("--model",default="models/conformal");b.add_argument("--input",type=Path,required=True);b.add_argument("--top-k",type=int,default=3)
    args=p.parse_args()
    if args.command=="train":
        model,report=train(args.alpha,args.seed)
        save_artifact(model,report,args.output,DATA,FEATURES)
        result=report
    else:
        model,meta=load_artifact(args.model)
        items=json.loads(args.input.read_text());items=items if isinstance(items,list) else [items]
        result=predict(model,meta["report"],items,args.top_k)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
