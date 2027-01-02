"""Threshold selection by calibration-query F1; held-out queries evaluated once."""
import argparse,json,hashlib
from pathlib import Path
from .data_loader import DATA
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,average_precision_score
from .data_loader import load
from .splitting import query_split
from .preprocessing import texts
from .similarity import matrix

def pair_scores(pool,query,pairs,method):
    m=matrix(pool,texts(query),method)
    return m[query.index.get_indexer(pairs.issue_a),pool.index.get_indexer(pairs.issue_b)],m

def report(y,s,threshold):
    pred=s>=threshold
    p,r,f,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return {"precision":float(p),"recall":float(r),"f1":float(f),"average_precision":float(average_precision_score(y,s)),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def run(seed=42,method="TF-IDF"):
    frame,pairs=load()
    pool,cal,test,calpairs,testpairs=query_split(frame,pairs,seed=seed)
    cs,_=pair_scores(pool,cal,calpairs,method)
    candidates=np.unique(np.r_[0,cs,1.000001])
    threshold=max(candidates,key=lambda t:(report(calpairs.is_duplicate,cs,t)["f1"],t))
    ts,ranking=pair_scores(pool,test,testpairs,method)
    metrics=report(testpairs.is_duplicate,ts,threshold)
    recalls=[]
    for row,g in zip(ranking,test.duplicate_group):
        relevant=(pool.duplicate_group==g).to_numpy()
        if g and relevant.any(): recalls.append(float(relevant[np.argsort(-row,kind="stable")[:5]].sum()/relevant.sum()))
    metrics["recall_at_5"]=float(np.mean(recalls)) if recalls else None
    signatures={name:hashlib.sha256((DATA/name).read_bytes()).hexdigest() for name in ("issues.csv","duplicate_pairs.csv")}
    return {"method":method,"seed":seed,"threshold":float(threshold),"dataset_sha256":signatures,
            "candidate_ids":[int(i) for i in pool.index],
            "calibration_queries":len(cal),"test_queries":len(test),"candidate_count":len(pool),
            "calibration":report(calpairs.is_duplicate,cs,threshold),"held_out":metrics}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=42);p.add_argument("--method",choices=["TF-IDF","MiniLM"],default="TF-IDF")
    p.add_argument("--output",type=Path,default=None)
    a=p.parse_args();report=run(a.seed,a.method)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in report.items() if k!="candidate_ids"},indent=2,allow_nan=False))
