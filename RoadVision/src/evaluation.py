"""Closed-set metrics; review flags evaluated separately from classification."""
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_score,log_loss,confusion_matrix,classification_report
from .config import NAMES

def review_flags(prob,images,config):
    order=np.sort(prob,axis=1)
    contrast=images.astype(np.float32).std(axis=(1,2)).mean(axis=1)/255
    return (order[:,-1]<config.review_score)|((order[:,-1]-order[:,-2])<config.review_margin)|(contrast<config.min_contrast)

def evaluate(y,p,images,config):
    pred=p.argmax(axis=1)
    review=review_flags(p,images,config)
    return {"rows":len(y),"accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "macro_precision":float(precision_score(y,pred,average="macro",zero_division=0)),
            "log_loss":float(log_loss(y,p,labels=np.arange(len(NAMES)))),
            "top_3_accuracy":float(np.any(np.argsort(-p,axis=1,kind="stable")[:,:3]==y[:,None],axis=1).mean()),
            "review_rate":float(review.mean()),
            "accepted_accuracy":float((pred[~review]==y[~review]).mean()) if (~review).any() else None,
            "confusion_matrix":confusion_matrix(y,pred,labels=np.arange(len(NAMES))).tolist(),
            "per_class":classification_report(y,pred,labels=np.arange(len(NAMES)),target_names=NAMES,output_dict=True,zero_division=0)}
