"""Metrics against recorded failure labels, not verified anomaly ground truth."""
from sklearn.metrics import (precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, average_precision_score, roc_auc_score, balanced_accuracy_score, accuracy_score)
from .config import TARGET, MODES

def binary_metrics(y, flags, scores, beta=2):
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    report = {"accuracy": float(accuracy_score(y, flags)),
              "balanced_accuracy": float(balanced_accuracy_score(y, flags)),
              "precision": float(precision_score(y, flags, zero_division=0)),
              "recall": float(recall_score(y, flags, zero_division=0)),
              "f1": float(f1_score(y, flags, zero_division=0)),
              "f_beta": float(fbeta_score(y, flags, beta=beta, zero_division=0)),
              "specificity": float(tn / (tn+fp)) if tn+fp else None,
              "average_precision": float(average_precision_score(y, scores)) if y.nunique()==2 else None,
              "roc_auc": float(roc_auc_score(y, scores)) if y.nunique()==2 else None,
              "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return report

def evaluate(out, beta=2):
    y = out[TARGET]
    failure = binary_metrics(y, out.failure_flag, out.failure_score, beta)
    anomaly = binary_metrics(y, out.anomaly_flag, out.anomaly_score, beta)
    review = binary_metrics(y, out.review_flag, out.review_flag.astype(float), beta)
    # The union is a binary review policy, not a continuous ranking.
    del review["average_precision"], review["roc_auc"]
    return {"failure_classifier": failure, "anomaly_vs_failure_proxy": anomaly,
            "combined_review_policy": review, "rows": len(out), "failures": int(y.sum()),
            "failure_modes": {m: {"count": int(out[m].sum()),
                                     "caught_by_classifier": int((out[m].astype(bool) & out.failure_flag).sum())}
                              for m in MODES}}
