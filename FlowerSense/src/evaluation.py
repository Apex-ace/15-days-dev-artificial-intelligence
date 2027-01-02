"""Multiclass evaluation on frozen held-out records."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report, confusion_matrix, log_loss)

def evaluate(model, x, y):
    scores = model.predict_proba(x)
    labels = model.classes_
    p = labels[np.argmax(scores,axis=1)]
    return {"accuracy":float(accuracy_score(y,p)),
            "balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),
            "macro_precision":float(precision_score(y,p,average="macro",zero_division=0)),
            "macro_recall":float(recall_score(y,p,average="macro",zero_division=0)),
            "log_loss":float(log_loss(y,scores,labels=labels)),
            "top_2_accuracy": float(np.mean(np.any(labels[np.argsort(-scores,axis=1,kind="stable")[:,:min(2,len(labels))]] == np.asarray(y)[:,None],axis=1))),
            "labels":labels.tolist(),
            "confusion_matrix":confusion_matrix(y,p,labels=labels).tolist(),
            "per_class":classification_report(y,p,labels=labels,output_dict=True,zero_division=0)}
