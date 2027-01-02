"""Evaluate pair classification and full-pool retrieval separately."""
import numpy as np
from sklearn.metrics import (precision_recall_curve,average_precision_score,roc_auc_score,
    precision_score,recall_score,f1_score,fbeta_score,confusion_matrix,accuracy_score)
from .similarity import score_labeled

def choose_threshold(y,scores,beta):
    p,r,t=precision_recall_curve(y,scores)
    b=beta**2
    value=np.divide((1+b)*p[:-1]*r[:-1],b*p[:-1]+r[:-1],out=np.zeros_like(t),where=(b*p[:-1]+r[:-1])!=0)
    return float(t[np.flatnonzero(np.isclose(value,value.max(),rtol=1e-12,atol=1e-12))[-1]])

def evaluate_scores(pairs,scores,threshold,beta=1):
    y=pairs.is_duplicate
    pred=scores>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"rows":len(y),"positives":int(y.sum()),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "f_beta":float(fbeta_score(y,pred,beta=beta,zero_division=0)),
            "accuracy":float(accuracy_score(y,pred)),
            "average_precision":float(average_precision_score(y,scores)),
            "roc_auc":float(roc_auc_score(y,scores)),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def ranking_metrics(pairs,scores,k=5):
    rows=pairs.assign(score=scores)
    recall=[];hits=[];mrr=[]
    for _, group in rows.groupby("issue_a",sort=False):
        ranked=group.sort_values("score",ascending=False,kind="stable").is_duplicate.to_numpy()
        rel=np.flatnonzero(ranked)
        if len(rel):
            recall.append(float(ranked[:k].sum()/len(rel)))
            hits.append(float(bool(ranked[:k].any())))
            mrr.append(1/(rel[0]+1))
    return {"queries":len(recall),f"recall_at_{k}":float(np.mean(recall)),
            f"hit_rate_at_{k}":float(np.mean(hits)),"mrr":float(np.mean(mrr))}

def evaluate(model,frame,labeled,expanded):
    full_scores=score_labeled(model,frame,expanded)
    return {"labeled_pairs":evaluate_scores(labeled,score_labeled(model,frame,labeled),model.threshold,model.config.beta),
            "full_pool_pairs":evaluate_scores(expanded,full_scores,model.threshold,model.config.beta),
            "retrieval":ranking_metrics(expanded,full_scores,model.config.top_k)}
