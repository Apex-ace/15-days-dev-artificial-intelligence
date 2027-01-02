"""Chronological train/calibration/test evaluation; failure labels used only for evaluation."""
import argparse,json
import numpy as np
from sklearn.metrics import roc_auc_score
from .data_loader import load, FILE, FEATURES
from .artifact import save_artifact
from .preprocessing import split_three
from .anomaly_detector import fit
from .prediction import score
from .evaluation import evaluate

def run(rate=.04,seed=42,n_estimators=200):
    train,cal,test=split_three(load())
    model=fit(train,rate=rate,random_state=seed,n_estimators=n_estimators)
    raw=score(model,cal)
    threshold=float(np.quantile(raw.score,1-rate,method="higher"))
    result=score(model,test,threshold)
    report,cm=evaluate(result)
    y=result["Machine failure"]
    report.update({"ROC AUC":float(roc_auc_score(y,result.score)) if y.nunique()>1 else None,
                   "failure_prevalence":float(y.mean())})
    return model,{"threshold":threshold,"alert_budget":rate,"seed":seed,
        "rows":{"train":len(train),"calibration":len(cal),"test":len(test)},
        "calibration_alert_rate":float((raw.score>threshold).mean()),
        "metrics":{k:None if v is None else float(v) for k,v in report.items()},
        "confusion_matrix":cm.tolist()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--rate",type=float,default=.04);p.add_argument("--seed",type=int,default=42);p.add_argument("--trees",type=int,default=200)
    p.add_argument("--output",default=None)
    a=p.parse_args();model,report=run(a.rate,a.seed,a.trees)
    if a.output: save_artifact(model,report,a.output,FILE,FEATURES)
    print(json.dumps(report,indent=2,allow_nan=False))
