"""Ordered sensor batch monitoring, incident windows and drift diagnostics."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .data_loader import load,FILE,FEATURES
from .preprocessing import split_three
from .experiment import run
from .artifact import save_artifact,load_artifact
from .prediction import score

def train(rate=.04,seed=42,trees=200):
    m,r=run(rate,seed,trees)
    fit,_,_=split_three(load())
    baseline={}
    for f in FEATURES:
        x=fit[f].dropna().to_numpy()
        q=np.quantile(x,[.01,.25,.5,.75,.99])
        baseline[f]={"q01":float(q[0]),"q99":float(q[4]),"median":float(q[2]),"iqr":float(q[3]-q[1])}
    return m,{**r,"kind":"monitor","sensor_baseline":baseline}

def monitor(model,report,frame,window=20):
    if report.get("kind")!="monitor":raise ValueError("Train monitoring model first")
    if not isinstance(window,int) or window<1 or frame.empty:raise ValueError("Nonempty data and positive window required")
    if set(FEATURES)-set(frame):raise ValueError("Missing sensor columns")
    x=frame[FEATURES].apply(pd.to_numeric,errors="raise")
    if np.isinf(x.to_numpy()).any() or (x<0).any().any() or (x[FEATURES[:2]]<=0).any().any() or x.isna().all(axis=1).any():
        raise ValueError("Invalid sensor values or entirely missing row")
    result=score(model,x,report["threshold"]).reset_index(drop=True)
    result.insert(0,"row",range(len(result)))
    result["rolling_alert_rate"]=result.flag.rolling(window,min_periods=1).mean()
    episodes=[];start=None;inc=[]
    for i,flag in enumerate(result.flag):
        if flag and start is None:start=i
        if flag:inc.append(len(episodes)+1)
        else:
            if start is not None:
                episodes.append({"id":len(episodes)+1,"start_row":start,"end_row":i-1,"length":i-start,
                                 "peak_score":float(result.score.iloc[start:i].max())});start=None
            inc.append(0)
    if start is not None:episodes.append({"id":len(episodes)+1,"start_row":start,"end_row":len(result)-1,"length":len(result)-start,"peak_score":float(result.score.iloc[start:].max())})
    result["incident_id"]=inc
    drift={}
    for f,b in report["sensor_baseline"].items():
        obs=x[f].dropna()
        shift=float(abs(obs.median()-b["median"])/b["iqr"]) if len(obs) and b["iqr"]>0 else None
        outside=float(((obs<b["q01"])|(obs>b["q99"])).mean()) if len(obs) else None
        drift[f]={"missing_rate":float(x[f].isna().mean()),"median_shift_iqr":shift,"outside_reference_rate":outside,
                  "review":bool((shift is not None and shift>1) or (outside is not None and outside>.1))}
    summary={"rows":len(result),"alerts":int(result.flag.sum()),"incidents":episodes,"sensor_drift":drift,
             "note":"Rows are consecutive observations, not timed failure events. Drift rules are heuristic, not calibrated failure probabilities."}
    return result,summary

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="command",required=True)
    a=s.add_parser("train");a.add_argument("--output",default="models/monitor");a.add_argument("--rate",type=float,default=.04);a.add_argument("--trees",type=int,default=200)
    b=s.add_parser("scan");b.add_argument("--model",default="models/monitor");b.add_argument("--input",type=Path,required=True);b.add_argument("--output",type=Path,default=Path("monitor_output"));b.add_argument("--window",type=int,default=20)
    args=p.parse_args()
    if args.command=="train":
        m,r=train(args.rate,trees=args.trees);save_artifact(m,r,args.output,FILE,FEATURES);print(json.dumps(r,indent=2));return
    m,meta=load_artifact(args.model);result,summary=monitor(m,meta["report"],pd.read_csv(args.input),args.window)
    args.output.mkdir(parents=True,exist_ok=True);result.to_csv(args.output/"alerts.csv",index=False)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in summary.items() if k!="incidents"},indent=2,allow_nan=False))
if __name__=="__main__":main()
