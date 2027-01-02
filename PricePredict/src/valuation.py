"""Full-feature property estimate, split-conformal interval and scenario analysis."""
import argparse,json,math
from pathlib import Path
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error,r2_score
from .load_data import load_data,FEATURES,TARGET,DATA
from .full_model import ALL_FEATURES,CATEGORICAL
from .splitting import holdout,folds
from .artifact import save_artifact,load_artifact,sample_frame

def train(alpha=.1,seed=42):
    if not 0<alpha<1: raise ValueError("alpha must be in (0,1)")
    data=load_data(); X=data[ALL_FEATURES].copy()
    allowed={}
    for c in CATEGORICAL:
        X[c]=X[c].astype("string").str.strip().str.lower()
        valid={"furnished","semi-furnished","unfurnished"} if c=="furnishingstatus" else {"yes","no"}
        if X[c].isna().any() or not set(X[c]).issubset(valid): raise ValueError(f"Invalid category in {c}")
        X[c]=X[c].astype(str);allowed[c]=sorted(set(X[c]))
    dev,test,yd,yt=holdout(X,data[TARGET],.2,seed,False)
    fit,cal,yf,yc=holdout(dev,yd,.25,seed+1,False)
    cv=folds(fit,yf,False,seed)
    def pre():return ColumnTransformer([("numeric",StandardScaler(),FEATURES),("category",OneHotEncoder(handle_unknown="error",sparse_output=False),CATEGORICAL)])
    models={"ridge":make_pipeline(pre(),Ridge(alpha=5)),
            "forest":make_pipeline(pre(),RandomForestRegressor(n_estimators=100,min_samples_leaf=4,random_state=seed,n_jobs=1)),
            "boost":make_pipeline(pre(),GradientBoostingRegressor(n_estimators=100,max_depth=2,random_state=seed))}
    scores={k:float(-cross_val_score(m,fit,yf,cv=cv,scoring="neg_mean_absolute_error",error_score="raise").mean()) for k,m in models.items()}
    name=min(scores,key=scores.get); model=models[name].fit(fit,yf)
    errors=np.abs(yc.to_numpy()-model.predict(cal)); rank=math.ceil((len(cal)+1)*(1-alpha))
    if rank>len(errors): raise ValueError("Calibration set too small for this alpha")
    q=float(np.sort(errors)[rank-1]); pred=model.predict(test)
    report={"kind":"split_conformal_regressor","model":name,"cv_mae":scores,"alpha":alpha,"radius":q,"seed":seed,
            "rows":{"fit":len(fit),"calibration":len(cal),"test":len(test)},"test":{"mae":float(mean_absolute_error(yt,pred)),"r2":float(r2_score(yt,pred)),"interval_coverage":float(np.mean(np.abs(yt.to_numpy()-pred)<=q)),"interval_width":2*q},
            "training_ranges":{c:[float(fit[c].min()),float(fit[c].max())] for c in FEATURES},"categories":allowed}
    return model,report

def estimate(model,report,values):
    if report.get("kind")!="split_conformal_regressor": raise ValueError("Train valuation model first")
    frame=sample_frame(values,ALL_FEATURES,CATEGORICAL);x=frame.iloc[0]
    if x.area<=0 or x.stories<1 or any(x[k]<0 or x[k]%1 for k in ("bedrooms","bathrooms","parking","stories")): raise ValueError("Invalid area or room counts")
    for k,valid in report["categories"].items():
        if x[k] not in valid: raise ValueError(f"Unknown category for {k}")
    p=float(model.predict(frame)[0]);q=report["radius"]
    outside=[k for k,(lo,hi) in report["training_ranges"].items() if not lo<=x[k]<=hi]
    return {"estimate":p,"interval":[p-q,p+q],"outside_training_range":outside,"status":"review" if outside or p<=0 else "estimate",
            "note":"Source units; marginal conformal interval under exchangeability, not a property valuation."}

def scenarios(model,report,base,changes):
    original=estimate(model,report,base)
    result=[]
    for i,change in enumerate(changes):
        if not isinstance(change,dict) or not set(change)<=set(ALL_FEATURES):
            result.append({"scenario":i,"status":"invalid","error":"Unknown scenario field"});continue
        try:
            value=estimate(model,report,{**base,**change})
            result.append({"scenario":i,"changes":change,**value,"difference":value["estimate"]-original["estimate"]})
        except (ValueError,TypeError) as exc:result.append({"scenario":i,"status":"invalid","error":str(exc)})
    return {"base":original,"scenarios":result,"note":"Scenario differences are model associations, not causal effects."}

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="command",required=True)
    a=s.add_parser("train");a.add_argument("--output",default="models/valuation");a.add_argument("--alpha",type=float,default=.1);a.add_argument("--seed",type=int,default=42)
    b=s.add_parser("predict");b.add_argument("--model",default="models/valuation");b.add_argument("--input",type=Path,required=True);b.add_argument("--scenarios",type=Path)
    args=p.parse_args()
    if args.command=="train":
        m,r=train(args.alpha,args.seed);save_artifact(m,r,args.output,DATA,ALL_FEATURES);result=r
    else:
        m,meta=load_artifact(args.model);base=json.loads(args.input.read_text());r=meta["report"]
        result=scenarios(m,r,base,json.loads(args.scenarios.read_text())) if args.scenarios else estimate(m,r,base)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
